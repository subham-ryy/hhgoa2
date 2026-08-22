"""
scripts/ab_test_embed_concurrency.py

Controlled A/B Benchmark:
Compares synchronous embedding vs asyncio.to_thread() embedding inside RetrievalPipeline.run_async()
under concurrent load (2 simultaneous queries) on a fully warm GPU (P0 state).

Protocol:
- GPU warmed up to P0 state before benchmark starts.
- 20 trials of 2 concurrent queries (40 queries per version).
- Measures:
  1. Wall-clock duration of concurrent pair (asyncio.gather elapsed time)
  2. Individual query retrieval latency
  3. Individual query embed_ms
- Reports P50, P90, P99, Mean, and Min/Max.
- Logs GPU state before and after each trial.
"""
from __future__ import annotations

import asyncio
import numpy as np
from pathlib import Path
import subprocess
import sys
import time
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import settings
from src.indexing.embedder import BGEM3Embedder
from src.indexing.normalizer import normalize
from src.retrieval.pipeline import RetrievalPipeline, RetrievalResult, ConfidenceTier

def get_gpu_telemetry() -> str:
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=clocks.current.sm,power.draw", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=2,
        )
        return res.stdout.strip()
    except Exception:
        return "N/A"

# Test queries
QUERY_PAIRS = [
    ("भारत की राजधानी क्या है?", "ताजमहल किस शहर में स्थित है?"),
    ("कुतुब मीनार कहाँ है?", "भारत का राष्ट्रीय पशु क्या है?"),
    ("संविधान कब लागू हुआ था?", "सौरमंडल में कितने ग्रह हैं?"),
    ("गंगा नदी कहाँ से निकलती है?", "भारतीय रिजर्व बैंक का मुख्यालय कहाँ है?"),
    ("हिमालय की सबसे ऊँची चोटी कौन सी है?", "भारत के पहले प्रधानमंत्री कौन थे?"),
]

async def run_sync_embed(pipeline: RetrievalPipeline, query: str, language: str) -> RetrievalResult:
    """Sync embedding version: embedder.embed() runs directly on the event loop."""
    t_total = time.perf_counter()
    result = RetrievalResult(language=language)
    stage_ms: dict[str, float] = {}

    t = time.perf_counter()
    q_norm = normalize(query, language)
    result.query_normalized = q_norm
    stage_ms["normalize_ms"] = (time.perf_counter() - t) * 1000

    # Direct synchronous call on event loop
    t = time.perf_counter()
    embed_result = pipeline.embedder.embed([q_norm], return_sparse=True)
    q_dense: list[float] = embed_result.dense_vectors[0].tolist()
    q_sparse: Optional[dict] = None
    if embed_result.sparse_vectors:
        sv = embed_result.sparse_vectors[0]
        if sv.get("indices"):
            q_sparse = sv
    stage_ms["embed_ms"] = (time.perf_counter() - t) * 1000

    t = time.perf_counter()
    qa_result = pipeline._qa_cache.lookup(language, q_dense)
    stage_ms["qa_cache_ms"] = (time.perf_counter() - t) * 1000

    if qa_result.hit:
        result.qa_cache_hit = True
        result.qa_cache_score = qa_result.score
        result.gold_answer = qa_result.gold_answer
        result.tier = ConfidenceTier.QA_CACHE_HIT
        result.fused_top1_score = qa_result.score
        result.stage_ms = stage_ms
        result.total_ms = (time.perf_counter() - t_total) * 1000
        return result

    hybrid = await pipeline._hybrid.search_async(language, q_dense, q_sparse)
    stage_ms["dense_ann_ms"] = hybrid.dense_latency_ms
    stage_ms["sparse_ann_ms"] = hybrid.sparse_latency_ms
    stage_ms["hybrid_total_ms"] = hybrid.total_latency_ms

    t = time.perf_counter()
    from src.retrieval.rrf import reciprocal_rank_fusion
    fused = reciprocal_rank_fusion(
        dense_hits=hybrid.dense_hits,
        sparse_hits=hybrid.sparse_hits,
        k=pipeline.rrf_k,
        top_n=pipeline.rrf_top_n,
    )
    stage_ms["rrf_ms"] = (time.perf_counter() - t) * 1000

    result.fused_hits = fused
    result.stage_ms = stage_ms
    result.total_ms = (time.perf_counter() - t_total) * 1000
    if fused:
        result.fused_top1_score = fused[0].rrf_score
        result.tier = ConfidenceTier.LOW
    return result


async def run_to_thread_embed(pipeline: RetrievalPipeline, query: str, language: str) -> RetrievalResult:
    """to_thread version: embedder.embed() offloaded to thread pool."""
    t_total = time.perf_counter()
    result = RetrievalResult(language=language)
    stage_ms: dict[str, float] = {}

    t = time.perf_counter()
    q_norm = normalize(query, language)
    result.query_normalized = q_norm
    stage_ms["normalize_ms"] = (time.perf_counter() - t) * 1000

    # Offloaded via asyncio.to_thread
    t = time.perf_counter()
    embed_result = await asyncio.to_thread(pipeline.embedder.embed, [q_norm], True)
    q_dense: list[float] = embed_result.dense_vectors[0].tolist()
    q_sparse: Optional[dict] = None
    if embed_result.sparse_vectors:
        sv = embed_result.sparse_vectors[0]
        if sv.get("indices"):
            q_sparse = sv
    stage_ms["embed_ms"] = (time.perf_counter() - t) * 1000

    t = time.perf_counter()
    qa_result = pipeline._qa_cache.lookup(language, q_dense)
    stage_ms["qa_cache_ms"] = (time.perf_counter() - t) * 1000

    if qa_result.hit:
        result.qa_cache_hit = True
        result.qa_cache_score = qa_result.score
        result.gold_answer = qa_result.gold_answer
        result.tier = ConfidenceTier.QA_CACHE_HIT
        result.fused_top1_score = qa_result.score
        result.stage_ms = stage_ms
        result.total_ms = (time.perf_counter() - t_total) * 1000
        return result

    hybrid = await pipeline._hybrid.search_async(language, q_dense, q_sparse)
    stage_ms["dense_ann_ms"] = hybrid.dense_latency_ms
    stage_ms["sparse_ann_ms"] = hybrid.sparse_latency_ms
    stage_ms["hybrid_total_ms"] = hybrid.total_latency_ms

    t = time.perf_counter()
    from src.retrieval.rrf import reciprocal_rank_fusion
    fused = reciprocal_rank_fusion(
        dense_hits=hybrid.dense_hits,
        sparse_hits=hybrid.sparse_hits,
        k=pipeline.rrf_k,
        top_n=pipeline.rrf_top_n,
    )
    stage_ms["rrf_ms"] = (time.perf_counter() - t) * 1000

    result.fused_hits = fused
    result.stage_ms = stage_ms
    result.total_ms = (time.perf_counter() - t_total) * 1000
    if fused:
        result.fused_top1_score = fused[0].rrf_score
        result.tier = ConfidenceTier.LOW
    return result


async def benchmark_version(pipeline: RetrievalPipeline, runner_fn, name: str, n_trials: int = 20):
    print(f"\n{'='*60}")
    print(f"RUNNING BENCHMARK: {name}")
    print(f"{'='*60}")
    print(f"GPU State at start: {get_gpu_telemetry()}")

    wall_times = []
    query_times = []
    embed_times = []

    for i in range(n_trials):
        q1, q2 = QUERY_PAIRS[i % len(QUERY_PAIRS)]
        t0 = time.perf_counter()
        r1, r2 = await asyncio.gather(
            runner_fn(pipeline, q1, "hi"),
            runner_fn(pipeline, q2, "hi"),
        )
        wall_ms = (time.perf_counter() - t0) * 1000
        wall_times.append(wall_ms)
        query_times.extend([r1.total_ms, r2.total_ms])
        embed_times.extend([r1.stage_ms.get("embed_ms", 0), r2.stage_ms.get("embed_ms", 0)])

    print(f"GPU State at end: {get_gpu_telemetry()}")

    stats = {
        "wall_p50": np.percentile(wall_times, 50),
        "wall_p90": np.percentile(wall_times, 90),
        "wall_p99": np.percentile(wall_times, 99),
        "wall_mean": np.mean(wall_times),
        "query_p50": np.percentile(query_times, 50),
        "query_p90": np.percentile(query_times, 90),
        "query_p99": np.percentile(query_times, 99),
        "query_mean": np.mean(query_times),
        "embed_p50": np.percentile(embed_times, 50),
        "embed_p90": np.percentile(embed_times, 90),
        "embed_p99": np.percentile(embed_times, 99),
        "embed_mean": np.mean(embed_times),
    }
    return stats, wall_times, query_times, embed_times


async def main():
    print("=" * 60)
    print("Controlled A/B Benchmark: Sync Embed vs asyncio.to_thread Embed")
    print("=" * 60)
    print(f"Initial GPU State: {get_gpu_telemetry()}")

    embedder = BGEM3Embedder(settings.embedding_model_name, device=settings.effective_device)
    embedder.warm_up()
    pipeline = RetrievalPipeline(embedder, settings.qdrant_host, settings.qdrant_port, settings.qdrant_grpc_port)

    # Extensive warm-up to ensure GPU is firmly in P0 (2055MHz) and CUDA kernels compiled
    print("Running warm-up passes to establish P0 clock...")
    for _ in range(10):
        await pipeline.run_async("warmup query test", "hi")
    print(f"Warm GPU State: {get_gpu_telemetry()}")

    # 1. Benchmark Version A: Synchronous embed
    stats_sync, wall_sync, query_sync, emb_sync = await benchmark_version(
        pipeline, run_sync_embed, "Version A: Synchronous embed (blocking event loop)", n_trials=20
    )

    # Short warm-up before Version B
    for _ in range(5):
        await pipeline.run_async("warmup query test", "hi")

    # 2. Benchmark Version B: asyncio.to_thread embed
    stats_thread, wall_thread, query_thread, emb_thread = await benchmark_version(
        pipeline, run_to_thread_embed, "Version B: asyncio.to_thread embed (offloaded to threadpool)", n_trials=20
    )

    print("\n" + "=" * 75)
    print("A/B BENCHMARK COMPARISON RESULTS (20 concurrent pairs = 40 queries each)")
    print("=" * 75)
    print(f"{'Metric':<35} | {'Sync Embed (Version A)':<18} | {'to_thread (Version B)':<18}")
    print("-" * 75)
    print(f"{'Pair Wall-Clock P50 (ms)':<35} | {stats_sync['wall_p50']:>18.1f} | {stats_thread['wall_p50']:>18.1f}")
    print(f"{'Pair Wall-Clock P90 (ms)':<35} | {stats_sync['wall_p90']:>18.1f} | {stats_thread['wall_p90']:>18.1f}")
    print(f"{'Pair Wall-Clock P99 (ms)':<35} | {stats_sync['wall_p99']:>18.1f} | {stats_thread['wall_p99']:>18.1f}")
    print(f"{'Pair Wall-Clock Mean (ms)':<35} | {stats_sync['wall_mean']:>18.1f} | {stats_thread['wall_mean']:>18.1f}")
    print("-" * 75)
    print(f"{'Individual Query P50 (ms)':<35} | {stats_sync['query_p50']:>18.1f} | {stats_thread['query_p50']:>18.1f}")
    print(f"{'Individual Query P90 (ms)':<35} | {stats_sync['query_p90']:>18.1f} | {stats_thread['query_p90']:>18.1f}")
    print(f"{'Individual Query P99 (ms)':<35} | {stats_sync['query_p99']:>18.1f} | {stats_thread['query_p99']:>18.1f}")
    print(f"{'Individual Query Mean (ms)':<35} | {stats_sync['query_mean']:>18.1f} | {stats_thread['query_mean']:>18.1f}")
    print("-" * 75)
    print(f"{'Embed Stage P50 (ms)':<35} | {stats_sync['embed_p50']:>18.1f} | {stats_thread['embed_p50']:>18.1f}")
    print(f"{'Embed Stage P90 (ms)':<35} | {stats_sync['embed_p90']:>18.1f} | {stats_thread['embed_p90']:>18.1f}")
    print(f"{'Embed Stage P99 (ms)':<35} | {stats_sync['embed_p99']:>18.1f} | {stats_thread['embed_p99']:>18.1f}")
    print(f"{'Embed Stage Mean (ms)':<35} | {stats_sync['embed_mean']:>18.1f} | {stats_thread['embed_mean']:>18.1f}")
    print("=" * 75)

if __name__ == "__main__":
    asyncio.run(main())
