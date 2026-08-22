"""
scripts/benchmark_after_fixes.py

Controlled before/after benchmark for the two fixes:
  Fix 1: Model warm-up (dummy inference at startup)
  Fix 2: Qdrant gRPC transport (instead of REST)

Methodology:
  - Load model + warm up (captures warmup cost separately)
  - Run 50 queries through the pipeline (same queries as Phase 2 and investigation)
  - Report per-stage percentiles
  - Compare against the Phase 2 and investigation baselines
"""
from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("benchmark_after_fixes")

from src.config import settings
from src.indexing.embedder import BGEM3Embedder
from src.retrieval.pipeline import RetrievalPipeline, ConfidenceTier


async def run_benchmark():
    # ── Step 1: Load model ──────────────────────────────────────────────────
    logger.info("=== Step 1: Load BGE-M3 model ===")
    embedder = BGEM3Embedder(
        model_name=settings.embedding_model_name,
        device=settings.effective_device,
        batch_size=settings.batch_size,
    )

    # ── Step 2: Warm up (Fix 1) ─────────────────────────────────────────────
    logger.info("=== Step 2: Warm-up (dummy inference) ===")
    warmup_ms = embedder.warm_up()
    logger.info(f"  Warm-up latency: {warmup_ms:.0f}ms")

    # ── Step 3: Create pipeline (Fix 2: gRPC transport) ─────────────────────
    logger.info("=== Step 3: Create pipeline with gRPC transport ===")
    pipeline = RetrievalPipeline(
        embedder=embedder,
        qdrant_host=settings.qdrant_host,
        qdrant_port=settings.qdrant_port,
        qdrant_grpc_port=settings.qdrant_grpc_port,
    )

    # ── Step 4: Full Pipeline Connection Warm-up ────────────────────────────
    logger.info("=== Step 4: Connection Warm-up (dummy pipeline query) ===")
    t_conn = time.perf_counter()
    await pipeline.run_async("warmup query for grpc channel", "hi")
    logger.info(f"  Connection warm-up latency: {(time.perf_counter() - t_conn) * 1000:.0f}ms")

    # ── Step 5: Load queries ────────────────────────────────────────────────
    parquet_path = "data/hinval/validation/hinval.parquet"
    df = pd.read_parquet(parquet_path, columns=["query", "Eng_Query", "query_type"]).head(50)
    logger.info(f"Loaded {len(df)} queries")
    
    import subprocess
    def get_gpu_state():
        try:
            res = subprocess.run(
                ["nvidia-smi", "--query-gpu=clocks.current.sm,power.draw", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=2
            )
            return res.stdout.strip()
        except:
            return "N/A"

    gpu_before = get_gpu_state()
    logger.info(f"[GPU BEFORE] {gpu_before} (MHz, W)")

    # ── Step 6: Run 50 queries ──────────────────────────────────────────────
    logger.info("=== Step 6: Running 50 queries (warm GPU, warm gRPC) ===")

    total_ms_list = []
    embed_ms_list = []
    qa_cache_ms_list = []
    retrieval_core_ms_list = []
    query_logs = []

    for idx, row in df.iterrows():
        query_text = str(row.get("query") or row.get("Eng_Query") or "")
        if not query_text.strip():
            continue

        res = await pipeline.run_async(query_text, "hi")

        total_ms_list.append(res.total_ms)
        embed_ms_list.append(res.stage_ms.get("embed_ms", 0))
        qa_cache_ms_list.append(res.stage_ms.get("qa_cache_ms", 0))

        core_ms = (
            res.stage_ms.get("embed_ms", 0)
            + res.stage_ms.get("hybrid_total_ms", 0)
            + res.stage_ms.get("rrf_ms", 0)
        )
        retrieval_core_ms_list.append(core_ms)

        query_logs.append({
            "query_idx": int(idx),
            "total_ms": round(res.total_ms, 2),
            "tier": res.tier.value,
            "stage_ms": {k: round(v, 2) for k, v in res.stage_ms.items()},
        })

    gpu_after = get_gpu_state()
    logger.info(f"[GPU AFTER] {gpu_after} (MHz, W)")

    # ── Step 7: Compute percentiles ─────────────────────────────────────────
    def pct(lst, p):
        s = sorted(lst)
        return s[int(len(s) * p)] if s else 0.0

    n = len(total_ms_list)

    report = {
        "n_queries": n,
        "warmup_ms": round(warmup_ms, 1),
        "transport": "gRPC (port 6334, prefer_grpc=True)",
        "device": settings.effective_device,
        "gpu_state_before": gpu_before,
        "gpu_state_after": gpu_after,
        "full_pipeline": {
            "p50_ms": round(pct(total_ms_list, 0.50), 1),
            "p70_ms": round(pct(total_ms_list, 0.70), 1),
            "p90_ms": round(pct(total_ms_list, 0.90), 1),
            "p99_ms": round(pct(total_ms_list, 0.99), 1),
            "max_ms": round(max(total_ms_list), 1),
        },
        "retrieval_core": {
            "p50_ms": round(pct(retrieval_core_ms_list, 0.50), 1),
            "p70_ms": round(pct(retrieval_core_ms_list, 0.70), 1),
            "p90_ms": round(pct(retrieval_core_ms_list, 0.90), 1),
        },
        "embed_ms": {
            "p50_ms": round(pct(embed_ms_list, 0.50), 1),
            "p70_ms": round(pct(embed_ms_list, 0.70), 1),
            "p90_ms": round(pct(embed_ms_list, 0.90), 1),
        },
        "qa_cache_ms": {
            "p50_ms": round(pct(qa_cache_ms_list, 0.50), 1),
            "p70_ms": round(pct(qa_cache_ms_list, 0.70), 1),
            "p90_ms": round(pct(qa_cache_ms_list, 0.90), 1),
        },
    }

    logger.info("\n" + "=" * 70)
    logger.info("FINAL BENCHMARK RESULTS (GPU Warm + gRPC Connection Warm)")
    logger.info("=" * 70)
    logger.info(f"  Transport: gRPC | Device: {settings.effective_device} | Warmup: {warmup_ms:.0f}ms")
    logger.info(f"  Full pipeline:    P50={report['full_pipeline']['p50_ms']}ms  P70={report['full_pipeline']['p70_ms']}ms  P90={report['full_pipeline']['p90_ms']}ms  P99={report['full_pipeline']['p99_ms']}ms")
    
    out_path = Path("eval/results/benchmark_final.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    logger.info(f"\nReport saved to {out_path}")

if __name__ == "__main__":
    asyncio.run(run_benchmark())
