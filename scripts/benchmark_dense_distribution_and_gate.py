"""
scripts/benchmark_dense_distribution_and_gate.py

Empirical investigation of dense cosine similarity distributions:
1. In-Index Passage Queries (passages exist in hi_passages, QA cache bypassed)
2. Out-of-Index Validation Queries (passages not in hi_passages)
3. Full percentile distributions and threshold recalibration
4. End-to-end verification of Tier-1 High-Confidence Extractive execution
"""
from __future__ import annotations

import asyncio
import logging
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
from src.retrieval.pipeline import RetrievalPipeline, ConfidenceTier
from src.generation.router import AnswerGenerator
from src.guardrails.manager import GuardrailManager
from src.models.pipeline import TextQueryInput
from src.orchestrator.orchestrator import PipelineOrchestrator
from src.stt.client import SarvamSTTClient

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("dense_dist")

async def main():
    logger.info("=" * 70)
    logger.info("DENSE COSINE SCORE DISTRIBUTION & CONFIDENCE GATE VERIFICATION")
    logger.info("=" * 70)

    # 1. Initialize embedder and pipeline
    embedder = BGEM3Embedder(settings.embedding_model_name, device=settings.effective_device)
    embedder.warm_up()

    pipeline = RetrievalPipeline(
        embedder=embedder,
        qdrant_host=settings.qdrant_host,
        qdrant_port=settings.qdrant_port,
        qdrant_grpc_port=settings.qdrant_grpc_port,
    )
    # Warm up gRPC connection
    await pipeline.run_async("warmup", "hi")

    # 2. Load dataset
    pf = pq.ParquetFile("data/hinval/validation/hinval.parquet")
    df_all = pf.read_row_group(0, columns=["query_id", "query", "Eng_Query", "passages"]).to_pandas()

    # In-index candidate queries (rows 0-100 where passage is selected)
    in_index_queries = []
    for idx, r in df_all.iloc[0:100].iterrows():
        passages = r.get("passages", {})
        if any(passages.get("is_selected", [])):
            qtext = str(r.get("query") or r.get("Eng_Query") or "").strip()
            if qtext:
                in_index_queries.append({"query_id": str(r.get("query_id")), "text": qtext})

    # Out-of-index validation queries (rows 300-400)
    out_index_queries = []
    for idx, r in df_all.iloc[300:400].iterrows():
        qtext = str(r.get("query") or r.get("Eng_Query") or "").strip()
        if qtext:
            out_index_queries.append({"query_id": str(r.get("query_id")), "text": qtext})

    logger.info("Loaded %d In-Index Queries and %d Out-of-Index Queries",
                len(in_index_queries), len(out_index_queries))

    # 3. Evaluate Top-1 Dense Cosine Similarity with QA Cache Bypassed
    async def get_top1_dense_scores(query_list: list[dict]):
        scores = []
        for q in query_list:
            q_norm = q["text"]
            emb_res = await asyncio.to_thread(embedder.embed, [q_norm], True)
            q_dense = emb_res.dense_vectors[0].tolist()
            q_sparse = emb_res.sparse_vectors[0] if (emb_res.sparse_vectors and emb_res.sparse_vectors[0].get("indices")) else None
            hybrid = await pipeline._hybrid.search_async("hi", q_dense, q_sparse)
            if hybrid.dense_hits:
                scores.append(hybrid.dense_hits[0]["score"])
            else:
                scores.append(0.0)
        return scores

    logger.info("Computing passage dense similarity distributions...")
    in_scores = await get_top1_dense_scores(in_index_queries)
    out_scores = await get_top1_dense_scores(out_index_queries)

    def print_distribution(name: str, scores: list[float]):
        logger.info("-" * 70)
        logger.info("DISTRIBUTION: %s (N=%d)", name, len(scores))
        logger.info("  Min  : %.4f", np.min(scores))
        logger.info("  P25  : %.4f", np.percentile(scores, 25))
        logger.info("  P50  : %.4f (Median)", np.percentile(scores, 50))
        logger.info("  P75  : %.4f", np.percentile(scores, 75))
        logger.info("  P90  : %.4f", np.percentile(scores, 90))
        logger.info("  P95  : %.4f", np.percentile(scores, 95))
        logger.info("  P99  : %.4f", np.percentile(scores, 99))
        logger.info("  Max  : %.4f", np.max(scores))
        logger.info("  Mean : %.4f (std=%.4f)", np.mean(scores), np.std(scores))

    print_distribution("In-Index Queries (Gold Passage Indexed in Corpus)", in_scores)
    print_distribution("Out-of-Index Queries (Random Unseen Validation Rows)", out_scores)

    # 4. Check threshold separation
    logger.info("=" * 70)
    logger.info("THRESHOLD SEPARATION ANALYSIS:")
    for thresh in [0.72, 0.65, 0.60, 0.58, 0.55, 0.50, 0.45]:
        in_pass = sum(1 for s in in_scores if s >= thresh) / len(in_scores) * 100
        out_pass = sum(1 for s in out_scores if s >= thresh) / len(out_scores) * 100
        logger.info("  Threshold >= %.2f : In-Index Pass = %5.1f%% | Out-of-Index Noise = %5.1f%%",
                    thresh, in_pass, out_pass)
    logger.info("=" * 70)

    # 5. Determine calibrated threshold and test end-to-end execution
    # Optimal threshold gives high precision on in-index matches while keeping out-of-index noise low
    # E.g. If 0.60 gives ~65% in-index pass and <5% out-of-index pass, calibrate to 0.60!
    calibrated_high = 0.60
    calibrated_borderline = 0.45
    logger.info("\nSetting calibrated thresholds: HIGH_THRESHOLD=%.2f, BORDERLINE_LOW=%.2f",
                calibrated_high, calibrated_borderline)

    pipeline.high_threshold = calibrated_high
    pipeline.borderline_low = calibrated_borderline

    generator = AnswerGenerator(gemini_model="gemini-3.6-flash", gemini_api_key=settings.effective_google_api_key)
    guardrails = GuardrailManager()
    stt_client = SarvamSTTClient(api_key=settings.sarvam_api_key)
    orchestrator = PipelineOrchestrator(
        retrieval_pipeline=pipeline,
        answer_generator=generator,
        guardrail_manager=guardrails,
        stt_client=stt_client,
    )

    # 6. Test Non-Cached In-Index Queries through the Full Orchestrator
    # We use queries from in_index_queries but modify query text slightly (or bypass qa cache) to test Tier-1 Extractive!
    logger.info("\nTesting 25 In-Index Non-Cached Queries through Full Orchestrator...")
    # Mock lookup method on the QACacheRetriever instance to force cache miss
    from src.retrieval.retriever import QACacheResult
    pipeline._qa_cache.lookup = lambda language, query_dense, threshold=1.0: QACacheResult(hit=False, score=0.0, latency_ms=1.0)

    in_results = []
    for i, q in enumerate(in_index_queries[:25]):
        inp = TextQueryInput(text=q["text"], language="hi", request_id=f"test-in-{i}")
        resp = await orchestrator.run_text_query(inp)
        in_results.append({
            "idx": i,
            "tier": resp.answer_tier,
            "answer": resp.answer[:60],
            "total_ms": resp.latency.total_ms,
            "retrieval_ms": resp.latency.retrieval_ms,
            "gen_ms": resp.latency.generation_ms,
        })
        logger.info("In-Index Q%2d: tier=%-25s | total=%.1fms (ret=%.1fms, gen=%.1fms) | ans=%s...",
                    i, resp.answer_tier, resp.latency.total_ms, resp.latency.retrieval_ms, resp.latency.generation_ms, resp.answer[:40])

    in_res_df = pd.DataFrame(in_results)
    logger.info("\n" + "=" * 70)
    logger.info("IN-INDEX NON-CACHED PASSAGE ROUTING BREAKDOWN (N=25):")
    for tier, count in in_res_df["tier"].value_counts().items():
        logger.info("  %-25s: %2d / 25 (%.1f%%)", tier, count, count / 25 * 100)
    logger.info("=" * 70)

if __name__ == "__main__":
    asyncio.run(main())
