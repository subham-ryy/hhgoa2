"""
scripts/investigate_p99_retrieval.py

Investigation of P99 Retrieval Latency Anomaly.
Runs 50 benchmark queries through the retrieval pipeline, records full per-stage breakdowns,
isolates P95-P100 percentile outliers, and analyzes root causes:
  - First-query-after-idle / GPU kernel launch / TCP connection setup
  - Sparse vs Dense ANN search variation
  - Token length / text length correlations
  - Reranker invocation
"""
from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("p99_investigation")

from src.config import settings
from src.indexing.embedder import BGEM3Embedder
from src.retrieval.pipeline import RetrievalPipeline, ConfidenceTier


async def run_investigation():
    logger.info("=== Loading Dataset and Initializing Embedder ===")
    local_parquet = Path("data/hinval/validation/hinval.parquet")
    if local_parquet.exists():
        parquet_path = str(local_parquet)
    else:
        parquet_path = hf_hub_download(
            repo_id="ai4bharat/MSMARCO-XI",
            filename="validation/hinval.parquet",
            repo_type="dataset",
            local_dir="data/hinval",
        )
    logger.info(f"Reading parquet columns from {parquet_path} ...")
    df = pd.read_parquet(parquet_path, columns=["query", "Eng_Query", "query_type"]).head(50)
    logger.info(f"Loaded {len(df)} query rows.")

    embedder = BGEM3Embedder(
        model_name=settings.embedding_model_name,
        device=settings.effective_device,
        batch_size=settings.batch_size,
    )
    pipeline = RetrievalPipeline(
        embedder=embedder,
        qdrant_host=settings.qdrant_host,
        qdrant_port=settings.qdrant_port,
    )

    logger.info(f"Running 50 queries through RetrievalPipeline (Device: {settings.effective_device}) ...")

    query_logs = []
    for idx, row in df.iterrows():
        query_text = str(row.get("query") or row.get("Eng_Query") or "")
        query_type = str(row.get("query_type") or "UNKNOWN")
        if not query_text.strip():
            continue

        t_start = time.perf_counter()
        res = await pipeline.run_async(query_text, "hi")
        total_wall_ms = (time.perf_counter() - t_start) * 1000

        logger.info(
            f"Query #{int(idx):02d} done in {res.total_ms:.1f}ms (wall={total_wall_ms:.1f}ms) | "
            f"Embed={res.stage_ms.get('embed_ms', 0):.1f}ms, ANN={res.stage_ms.get('hybrid_total_ms', 0):.1f}ms, "
            f"Rerank={res.stage_ms.get('rerank_ms', 0):.1f}ms | Tier={res.tier.value}"
        )

        entry = {
            "query_idx": int(idx),
            "query_text": query_text,
            "query_type": query_type,
            "char_len": len(query_text),
            "word_count": len(query_text.split()),
            "tier": res.tier.value,
            "qa_cache_hit": res.qa_cache_hit,
            "fused_top1_score": round(res.fused_top1_score, 4),
            "reported_total_ms": round(res.total_ms, 2),
            "wall_clock_total_ms": round(total_wall_ms, 2),
            "stage_ms": {k: round(v, 2) for k, v in res.stage_ms.items()},
        }
        query_logs.append(entry)

    # Sort queries by total latency
    sorted_by_latency = sorted(query_logs, key=lambda x: x["reported_total_ms"])
    n = len(sorted_by_latency)

    def get_pct(p):
        return sorted_by_latency[int(n * p)]["reported_total_ms"]

    p50 = get_pct(0.50)
    p70 = get_pct(0.70)
    p90 = get_pct(0.90)
    p95 = get_pct(0.95)
    p99 = sorted_by_latency[-1]["reported_total_ms"]

    logger.info("\n--- Retrieval Latency Percentiles (50 queries) ---")
    logger.info(f"  P50 : {p50:.2f} ms")
    logger.info(f"  P70 : {p70:.2f} ms")
    logger.info(f"  P90 : {p90:.2f} ms")
    logger.info(f"  P95 : {p95:.2f} ms")
    logger.info(f"  P99 / Max : {p99:.2f} ms")

    # Isolate P95 to P100 outliers
    p95_outliers = [q for q in sorted_by_latency if q["reported_total_ms"] >= p95]

    logger.info("\n================ P95-P100 OUTLIER BREAKDOWN ================")
    for q in p95_outliers:
        logger.info(
            f"Query #{q['query_idx']:02d} | Total: {q['reported_total_ms']:.2f}ms | "
            f"Type: {q['query_type']} | Words: {q['word_count']} | Tier: {q['tier']}"
        )
        logger.info(f"  Text: {q['query_text']}")
        logger.info(f"  Stage Breakdown: {q['stage_ms']}")

    # Check Query #0 (First query after startup) specifically
    q0 = query_logs[0]
    logger.info(f"\nQuery #00 (First query executed) stats:")
    logger.info(f"  Total: {q0['reported_total_ms']:.2f}ms | Embed: {q0['stage_ms'].get('embed_ms', 0):.2f}ms | QA Cache: {q0['stage_ms'].get('qa_cache_ms', 0):.2f}ms")

    # Save detailed JSON report
    report = {
        "summary": {
            "n_queries": n,
            "p50_ms": p50,
            "p70_ms": p70,
            "p90_ms": p90,
            "p95_ms": p95,
            "p99_ms": p99,
        },
        "query_0_cold_start": q0,
        "p95_outliers": p95_outliers,
        "all_queries_ranked": sorted_by_latency,
    }

    out_path = Path("eval/results/investigation_p99_retrieval_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    logger.info(f"\nDetailed report saved to {out_path}")


if __name__ == "__main__":
    asyncio.run(run_investigation())
