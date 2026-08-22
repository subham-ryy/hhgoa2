"""
scripts/reverify_confidence_and_circuit_breaker.py

Targeted re-verification script:
  1. Validates corrected Tier-1 vs Tier-2 routing split across 50 targeted queries (25 in-corpus, 25 out-of-corpus).
  2. Verifies Circuit Breaker fast-fail latency on Tier-2 rate-limit exhaustion.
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
from src.generation.router import AnswerGenerator
from src.guardrails.manager import GuardrailManager
from src.indexing.embedder import BGEM3Embedder
from src.models.pipeline import TextQueryInput
from src.orchestrator.orchestrator import PipelineOrchestrator
from src.retrieval.pipeline import RetrievalPipeline
from src.stt.client import SarvamSTTClient

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("reverify")

async def run_targeted_verification():
    logger.info("=" * 65)
    logger.info("TARGETED RE-VERIFICATION: ROUTING SPLIT & CIRCUIT BREAKER")
    logger.info("=" * 65)

    # 1. Initialize Pipeline & Orchestrator
    embedder = BGEM3Embedder(settings.embedding_model_name, device=settings.effective_device)
    embedder.warm_up()

    pipeline = RetrievalPipeline(
        embedder=embedder,
        qdrant_host=settings.qdrant_host,
        qdrant_port=settings.qdrant_port,
        qdrant_grpc_port=settings.qdrant_grpc_port,
    )
    generator = AnswerGenerator(gemini_model="gemini-3.6-flash", gemini_api_key=settings.effective_google_api_key)
    guardrails = GuardrailManager()
    stt_client = SarvamSTTClient(api_key=settings.sarvam_api_key)

    orchestrator = PipelineOrchestrator(
        retrieval_pipeline=pipeline,
        answer_generator=generator,
        guardrail_manager=guardrails,
        stt_client=stt_client,
    )

    # 2. Warm up retrieval pipeline (embedder + Qdrant gRPC channel)
    logger.info("Warming up RetrievalPipeline and Qdrant gRPC...")
    try:
        await pipeline.run_async("warmup query", "hi")
    except Exception:
        pass
    await pipeline.run_async("warmup query", "hi")
    logger.info("Warmup complete.")

    # 3. Sample 50 queries: 25 in-corpus (rows 0-25) + 25 out-of-corpus (rows 300-325)
    pf = pq.ParquetFile("data/hinval/validation/hinval.parquet")
    df_all = pf.read_row_group(0, columns=["query_id", "query", "Eng_Query", "query_type"]).to_pandas()
    
    df_in_corpus = df_all.iloc[0:25]
    df_out_corpus = df_all.iloc[300:325]
    combined_df = pd.concat([df_in_corpus, df_out_corpus]).reset_index(drop=True)
    queries = combined_df.to_dict(orient="records")
    logger.info("Prepared 50 queries: 25 in-corpus (rows 0-25) + 25 out-of-corpus (rows 300-325)")

    # 4. Execute 50 queries through the pipeline
    results = []
    logger.info("\nExecuting 50-query batch...")

    for i, q in enumerate(queries):
        is_in_corpus = (i < 25)
        qtext = str(q.get("query") or q.get("Eng_Query") or "")
        qtype = str(q.get("query_type", "UNKNOWN"))
        qid = str(q.get("query_id", f"q-{i}"))

        inp = TextQueryInput(text=qtext, language="hi", request_id=qid)
        resp = await orchestrator.run_text_query(inp)

        lat = resp.latency
        results.append({
            "query_idx": i,
            "is_in_corpus": is_in_corpus,
            "query_type": qtype,
            "answer_tier": resp.answer_tier,
            "grounded": resp.grounded,
            "confidence": resp.confidence,
            "retrieval_ms": lat.retrieval_ms,
            "generation_ms": lat.generation_ms,
            "total_ms": lat.total_ms,
        })
        logger.info("Query %2d [%s] tier=%-15s | total=%.1fms (retrieval=%.1fms, gen=%.1fms)",
                    i, "IN-CORPUS" if is_in_corpus else "OUT-CORPUS", resp.answer_tier, lat.total_ms, lat.retrieval_ms, lat.generation_ms)

    res_df = pd.DataFrame(results)

    # 4. Analyze Routing Split
    in_c = res_df[res_df["is_in_corpus"] == True]
    out_c = res_df[res_df["is_in_corpus"] == False]

    logger.info("\n" + "=" * 65)
    logger.info("CORRECTED TIER-1 VS TIER-2 ROUTING SPLIT")
    logger.info("=" * 65)
    logger.info("IN-CORPUS QUERIES (Rows 0-25, N=25):")
    for tier, count in in_c["answer_tier"].value_counts().items():
        logger.info("  %-20s: %2d / 25 (%.1f%%)", tier, count, count / 25 * 100)

    logger.info("\nOUT-OF-CORPUS QUERIES (Rows 300-325, N=25):")
    for tier, count in out_c["answer_tier"].value_counts().items():
        logger.info("  %-20s: %2d / 25 (%.1f%%)", tier, count, count / 25 * 100)

    logger.info("\nOVERALL 50-QUERY BATCH (N=50):")
    for tier, count in res_df["answer_tier"].value_counts().items():
        logger.info("  %-20s: %2d / 50 (%.1f%%)", tier, count, count / 50 * 100)

    # 5. Circuit Breaker Fallback Latency Analysis
    fallback_queries = res_df[res_df["answer_tier"] == "fallback"]
    if len(fallback_queries) > 0:
        logger.info("\n" + "=" * 65)
        logger.info("CIRCUIT BREAKER FALLBACK LATENCY")
        logger.info("=" * 65)
        first_fallback = fallback_queries.iloc[0]
        subsequent_fallbacks = fallback_queries.iloc[1:] if len(fallback_queries) > 1 else fallback_queries
        
        logger.info("First 429 Trip (attempt 1 only, no retry wait): gen_ms = %.2f ms", first_fallback["generation_ms"])
        if len(subsequent_fallbacks) > 0:
            logger.info("Subsequent Circuit-Open Fallbacks (N=%d)     : P50=%.2f ms, P90=%.2f ms, Mean=%.2f ms",
                        len(subsequent_fallbacks),
                        np.percentile(subsequent_fallbacks["generation_ms"], 50),
                        np.percentile(subsequent_fallbacks["generation_ms"], 90),
                        np.mean(subsequent_fallbacks["generation_ms"]))

    logger.info("=" * 65)

if __name__ == "__main__":
    asyncio.run(run_targeted_verification())
