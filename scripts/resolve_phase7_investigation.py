"""
scripts/resolve_phase7_investigation.py

Resolves all 4 Phase 7 investigation items empirically:
1. Chunking Ablation with Hindi-only filter (testing if Strategy G English duplicates caused the lower Recall@5).
2. Cause of retrieval latency regression (GPU clock behavior with/without inter-query delays and to_thread).
3. Tier-1 vs Tier-2 routing analysis: why 99.8% routed to Tier-2 (RRF score vs Cosine score threshold bug).
"""
from __future__ import annotations

import asyncio
import logging
import subprocess
import sys
import time
from pathlib import Path
import pyarrow.parquet as pq
import pandas as pd
import numpy as np

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import settings
from src.indexing.embedder import BGEM3Embedder
from src.indexing.normalizer import normalize
from src.retrieval.rrf import reciprocal_rank_fusion
from qdrant_client import AsyncQdrantClient
from qdrant_client.http.models import SparseVector, MatchValue, FieldCondition, Filter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("investigate_phase7")

def get_gpu_telemetry():
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=clocks.current.sm,power.draw", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=2,
        )
        parts = [p.strip() for p in res.stdout.strip().split(",")]
        if len(parts) == 2:
            return int(parts[0]), float(parts[1])
    except Exception:
        pass
    return None, None

async def run_chunking_ablation_hindi_only():
    logger.info("=" * 65)
    logger.info("ITEM 1: CHUNKING ABLATION WITH HINDI-ONLY FILTER")
    logger.info("=" * 65)

    pf = pq.ParquetFile("data/hinval/validation/hinval.parquet")
    df = pf.read_row_group(0).to_pandas().head(200)
    rows = df.to_dict(orient="records")

    eval_queries = []
    for r in rows:
        qid = str(r.get("query_id"))
        qtext = str(r.get("query") or r.get("Eng_Query") or "")
        passages = r.get("passages", {})
        is_sel = passages.get("is_selected", [])
        if any(is_sel):
            eval_queries.append({
                "query_id": qid,
                "query_text": qtext,
                "query_type": r.get("query_type", "UNKNOWN"),
            })

    logger.info("Loaded %d queries with ground truth passages", len(eval_queries))

    embedder = BGEM3Embedder(settings.embedding_model_name, device=settings.effective_device)
    embedder.warm_up()
    client = AsyncQdrantClient(host=settings.qdrant_host, port=settings.qdrant_grpc_port, prefer_grpc=True)

    r5_base, mrr_base = [], []
    r5_full, mrr_full = [], []
    r5_hindi_only, mrr_hindi_only = [], []

    async def search(coll: str, q_dense, q_sparse, filter_obj=None, top_k=20):
        async def _d():
            resp = await client.query_points(
                collection_name=coll, query=q_dense, using="dense",
                query_filter=filter_obj, limit=top_k, with_payload=True
            )
            return [{"chunk_id": str(p.id), "score": p.score, "payload": p.payload or {}} for p in resp.points]

        async def _s():
            if not q_sparse or not q_sparse.get("indices"):
                return []
            sv = SparseVector(indices=q_sparse["indices"], values=q_sparse["values"])
            resp = await client.query_points(
                collection_name=coll, query=sv, using="sparse",
                query_filter=filter_obj, limit=top_k, with_payload=True
            )
            return [{"chunk_id": str(p.id), "score": p.score, "payload": p.payload or {}} for p in resp.points]

        dh, sh = await asyncio.gather(_d(), _s())
        fused = reciprocal_rank_fusion(dh, sh, k=60, top_n=top_k)
        return [{"chunk_id": r.chunk_id, "rrf_score": r.rrf_score, "dense_score": r.dense_score, "payload": r.payload} for r in fused]

    hindi_filter = Filter(must=[
        FieldCondition(key="language", match=MatchValue(value="hi")),
        FieldCondition(key="source_variant", match=MatchValue(value="translated")),
    ])
    all_filter = Filter(must=[FieldCondition(key="language", match=MatchValue(value="hi"))])

    for q in eval_queries:
        qid = q["query_id"]
        q_norm = normalize(q["query_text"], "hi")
        emb_res = embedder.embed([q_norm], return_sparse=True)
        q_dense = emb_res.dense_vectors[0].tolist()
        q_sparse = emb_res.sparse_vectors[0] if emb_res.sparse_vectors else {}

        hits_base, hits_full, hits_hi = await asyncio.gather(
            search("hi_passages_baseline_c", q_dense, q_sparse, all_filter),
            search("hi_passages", q_dense, q_sparse, all_filter),
            search("hi_passages", q_dense, q_sparse, hindi_filter),
        )

        def eval_hits(hits):
            rank = None
            for idx, h in enumerate(hits):
                p = h.get("payload", {})
                if str(p.get("parent_query_id")) == qid and p.get("is_selected"):
                    rank = idx + 1
                    break
            r5 = 1 if rank and rank <= 5 else 0
            mrr = 1.0 / rank if rank else 0.0
            return r5, mrr

        b_r5, b_mrr = eval_hits(hits_base)
        f_r5, f_mrr = eval_hits(hits_full)
        h_r5, h_mrr = eval_hits(hits_hi)

        r5_base.append(b_r5)
        mrr_base.append(b_mrr)
        r5_full.append(f_r5)
        mrr_full.append(f_mrr)
        r5_hindi_only.append(h_r5)
        mrr_hindi_only.append(h_mrr)

    res_base_r5 = np.mean(r5_base) * 100
    res_base_mrr = np.mean(mrr_base)
    res_full_r5 = np.mean(r5_full) * 100
    res_full_mrr = np.mean(mrr_full)
    res_hi_r5 = np.mean(r5_hindi_only) * 100
    res_hi_mrr = np.mean(mrr_hindi_only)

    logger.info("=" * 70)
    logger.info("CHUNKING ABLATION CONTROLLED COMPARISON (%d queries):", len(eval_queries))
    logger.info("%-38s | %-12s | %-10s | %-10s", "Configuration", "Recall@5 (%)", "MRR", "Delta R@5")
    logger.info("-" * 70)
    logger.info("%-38s | %10.2f %% | %10.4f | %s", "1. Strategy C Baseline (Fixed 256)", res_base_r5, res_base_mrr, "baseline")
    logger.info("%-38s | %10.2f %% | %10.4f | %+.2f %%", "2. Full Suite (with Strategy G English)", res_full_r5, res_full_mrr, res_full_r5 - res_base_r5)
    logger.info("%-38s | %10.2f %% | %10.4f | %+.2f %%", "3. Full Suite (Hindi-Only, No Strategy G)", res_hi_r5, res_hi_mrr, res_hi_r5 - res_base_r5)
    logger.info("=" * 70)

async def test_retrieval_latency_mechanics():
    logger.info("\n" + "=" * 65)
    logger.info("ITEM 2: RETRIEVAL LATENCY ROOT CAUSE ANALYSIS")
    logger.info("=" * 65)

    embedder = BGEM3Embedder(settings.embedding_model_name, device=settings.effective_device)
    embedder.warm_up()

    test_queries = [
        "प्रति मिनट विशिष्ट शब्दों की टाइपिंग",
        "मेरा मासिक धर्म क्यों नहीं आ रहा है?",
        "प्रांगण के लिए बजरी के प्रकार",
        "जब गुलामों को मुक्त कर दिया गया तो क्या हुआ",
        "आनुवंशिकी और वंशानुगतता के बीच क्या अंतर है?",
    ] * 6  # 30 queries

    # Test A: Tight sequential loop (P0 sustained)
    logger.info("Running Test A: 30 sequential queries with NO delay (tight loop)...")
    times_tight = []
    for q in test_queries:
        t0 = time.perf_counter()
        _ = await asyncio.to_thread(embedder.embed, [q], True)
        times_tight.append((time.perf_counter() - t0) * 1000)

    # Test B: Sequential loop with 600ms delay between queries (simulating Gemini 429 latency)
    logger.info("Running Test B: 15 queries with 600ms delay between queries (simulating Gemini wait)...")
    times_delayed = []
    clocks_delayed = []
    for q in test_queries[:15]:
        await asyncio.sleep(0.6)  # 600ms network pause
        clk, _ = get_gpu_telemetry()
        clocks_delayed.append(clk)
        t0 = time.perf_counter()
        _ = await asyncio.to_thread(embedder.embed, [q], True)
        times_delayed.append((time.perf_counter() - t0) * 1000)

    logger.info("=" * 70)
    logger.info("EMBED LATENCY EXPERIMENTAL COMPARISON:")
    logger.info("Test A (Tight loop, no pause) : P50=%.1fms, P90=%.1fms, P99=%.1fms (Mean=%.1fms)",
                np.percentile(times_tight, 50), np.percentile(times_tight, 90), np.percentile(times_tight, 99), np.mean(times_tight))
    logger.info("Test B (600ms delay per query): P50=%.1fms, P90=%.1fms, P99=%.1fms (Mean=%.1fms)",
                np.percentile(times_delayed, 50), np.percentile(times_delayed, 90), np.percentile(times_delayed, 99), np.mean(times_delayed))
    logger.info("GPU Clocks observed before inference during 600ms pauses: %s", clocks_delayed[:5])
    logger.info("=" * 70)

async def test_confidence_routing_logic():
    logger.info("\n" + "=" * 65)
    logger.info("ITEM 3: TIER-1 VS TIER-2 ROUTING GATE ANALYSIS")
    logger.info("=" * 65)

    pf = pq.ParquetFile("data/hinval/validation/hinval.parquet")
    df = pf.read_row_group(0).to_pandas().head(100)
    queries = df.to_dict(orient="records")

    from src.retrieval.pipeline import RetrievalPipeline
    embedder = BGEM3Embedder(settings.embedding_model_name, device=settings.effective_device)
    embedder.warm_up()
    pipeline = RetrievalPipeline(embedder=embedder)

    fused_scores = []
    dense_scores = []
    qa_cache_hits = 0

    for q in queries:
        qtext = str(q.get("query") or q.get("Eng_Query") or "")
        ret = await pipeline.run_async(qtext, "hi")
        if ret.qa_cache_hit:
            qa_cache_hits += 1
        if ret.top_passages:
            dense_scores.append(ret.top_passages[0].get("dense_score", 0.0))
        fused_scores.append(ret.fused_top1_score)

    logger.info("Total Queries Evaluated: %d", len(queries))
    logger.info("QA Cache Hits: %d (%.1f%%)", qa_cache_hits, qa_cache_hits / len(queries) * 100)
    logger.info("fused_top1_score (RRF fraction): Max=%.4f, Mean=%.4f, Min=%.4f",
                max(fused_scores), np.mean(fused_scores), min(fused_scores))
    logger.info("top_passage dense_score (Cosine similarity): Max=%.4f, Mean=%.4f, P90=%.4f, Min=%.4f",
                max(dense_scores), np.mean(dense_scores), np.percentile(dense_scores, 90), min(dense_scores))
    logger.info("Queries with dense_score >= 0.72 (High Confidence Tier-1): %d / %d (%.1f%%)",
                sum(1 for s in dense_scores if s >= 0.72), len(dense_scores),
                sum(1 for s in dense_scores if s >= 0.72) / len(dense_scores) * 100)

async def main():
    await run_chunking_ablation_hindi_only()
    await test_retrieval_latency_mechanics()
    await test_confidence_routing_logic()

if __name__ == "__main__":
    asyncio.run(main())
