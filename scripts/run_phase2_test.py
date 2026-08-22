"""
scripts/run_phase2_test.py

Phase 2 validation script.

Tests:
  1. Import sanity — all retrieval modules load correctly
  2. RRF unit test — deterministic fusion with synthetic data
  3. Retrieval pipeline smoke test — 10 Hindi queries from hinval.parquet
     through the full pipeline: embed → QA-cache → hybrid ANN → RRF → gate
  4. 50-query latency profiling — P50/P70/P90 of total retrieval time
     Goal: P70 ≤ 200ms (full pipeline), P70 ≤ 60ms (embed→ANN→RRF only)

Run from project root:
    python scripts/run_phase2_test.py

Qdrant must be running on localhost:6333 with hi_passages + hi_qa_cache indexed
(from run_phase1_test.py run already completed).
"""
from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("phase2_test")


# ── 1. Import sanity ──────────────────────────────────────────────────────────
logger.info("=== STEP 1: Import sanity check ===")
from src.config import settings
logger.info("  Config OK  device=%s  effective=%s", settings.device, settings.effective_device)

from src.retrieval.rrf import reciprocal_rank_fusion, RRFResult
logger.info("  RRF import OK")

from src.retrieval.retriever import QACacheRetriever, HybridRetriever, HIGH_THRESHOLD, BORDERLINE_LOW
logger.info("  Retrievers import OK  HIGH=%.2f  BORD_LOW=%.2f", HIGH_THRESHOLD, BORDERLINE_LOW)

from src.retrieval.reranker import AdaptiveReranker
logger.info("  AdaptiveReranker import OK")

from src.retrieval.pipeline import RetrievalPipeline, ConfidenceTier
logger.info("  RetrievalPipeline import OK")

logger.info("  ALL IMPORTS PASSED")


# ── 2. RRF unit test ──────────────────────────────────────────────────────────
logger.info("\n=== STEP 2: RRF unit test ===")

dense_test = [
    {"chunk_id": "A", "score": 0.9, "payload": {"text": "doc A"}},
    {"chunk_id": "B", "score": 0.8, "payload": {"text": "doc B"}},
    {"chunk_id": "C", "score": 0.7, "payload": {"text": "doc C"}},
]
sparse_test = [
    {"chunk_id": "B", "score": 0.95, "payload": {"text": "doc B"}},
    {"chunk_id": "D", "score": 0.85, "payload": {"text": "doc D"}},
    {"chunk_id": "A", "score": 0.75, "payload": {"text": "doc A"}},
]

fused = reciprocal_rank_fusion(dense_test, sparse_test, k=60, top_n=5)
assert len(fused) == 4, f"Expected 4 unique chunks, got {len(fused)}"
assert fused[0].chunk_id == "B", f"B should rank first (top in sparse, #2 in dense). Got {fused[0].chunk_id}"
assert fused[1].chunk_id == "A", f"A should rank second. Got {fused[1].chunk_id}"

# Score sanity: B score = 1/(60+2) + 1/(60+1) = 0.01613 + 0.01639 ≈ 0.03252
expected_b = 1.0/62 + 1.0/61
assert abs(fused[0].rrf_score - expected_b) < 1e-6, f"RRF score mismatch: {fused[0].rrf_score} vs {expected_b}"

logger.info("  RRF unit test PASSED  fused order=%s", [r.chunk_id for r in fused])


# ── 3. Retrieval pipeline smoke test (10 queries) ─────────────────────────────
logger.info("\n=== STEP 3: Pipeline smoke test (10 Hindi queries) ===")

import pandas as pd
from huggingface_hub import hf_hub_download
from src.indexing.embedder import BGEM3Embedder

LANGUAGE = "hi"
N_SMOKE = 10

logger.info("Loading hinval.parquet (cached) ...")
parquet_path = hf_hub_download(
    repo_id="ai4bharat/MSMARCO-XI",
    filename="validation/hinval.parquet",
    repo_type="dataset",
    local_dir="data/hinval",
)
df = pd.read_parquet(parquet_path).head(N_SMOKE)

logger.info("Loading BGE-M3 embedder ...")
embedder = BGEM3Embedder(
    model_name=settings.embedding_model_name,
    device=settings.effective_device,
    batch_size=settings.batch_size,
)

pipeline = RetrievalPipeline(
    embedder=embedder,
    qdrant_host=settings.qdrant_host,
    qdrant_port=settings.qdrant_port,
    reranker_model=None,          # No reranker for smoke test
    high_threshold=HIGH_THRESHOLD,
    borderline_low=BORDERLINE_LOW,
)

logger.info("Running %d queries through full pipeline ...", N_SMOKE)

tier_counts = {t.value: 0 for t in ConfidenceTier}
results_summary = []

async def run_smoke():
    for i, row in df.iterrows():
        query = str(row.get("query") or row.get("Eng_Query") or "")
        if not query.strip():
            continue

        result = await pipeline.run_async(query, LANGUAGE)
        tier_counts[result.tier.value] += 1

        log_line = (
            f"  Q{i:02d} tier={result.tier.value:<16} "
            f"top1={result.fused_top1_score:.4f}  "
            f"total={result.total_ms:.1f}ms  "
            f"stages: embed={result.stage_ms.get('embed_ms',0):.1f}ms "
            f"ann={result.stage_ms.get('hybrid_total_ms',0):.1f}ms "
            f"rrf={result.stage_ms.get('rrf_ms',0):.1f}ms "
            f"qa_cache={result.stage_ms.get('qa_cache_ms',0):.1f}ms"
        )
        logger.info(log_line)

        if result.qa_cache_hit:
            logger.info("    → QA CACHE gold_answer: %s", result.gold_answer[:80])
        elif result.top_passages:
            logger.info("    → top passage: %s", result.top_passages[0].get("text", "")[:80])

        results_summary.append({
            "query": query[:60],
            "tier": result.tier.value,
            "fused_top1": round(result.fused_top1_score, 4),
            "total_ms": round(result.total_ms, 1),
            **{k: round(v, 1) for k, v in result.stage_ms.items()},
        })

asyncio.run(run_smoke())

logger.info("\nTier distribution: %s", tier_counts)
assert sum(tier_counts.values()) >= N_SMOKE - 2, "Too many skipped queries — check indexing"


# ── 4. 50-query latency profiling ─────────────────────────────────────────────
logger.info("\n=== STEP 4: 50-query latency profiling ===")

df50 = pd.read_parquet(parquet_path).head(50)

total_ms_list: list[float] = []
retrieval_core_ms_list: list[float] = []  # embed + ann + rrf (no rerank)

async def run_latency():
    for _, row in df50.iterrows():
        query = str(row.get("query") or row.get("Eng_Query") or "")
        if not query.strip():
            continue
        result = await pipeline.run_async(query, LANGUAGE)
        total_ms_list.append(result.total_ms)
        core_ms = (
            result.stage_ms.get("embed_ms", 0)
            + result.stage_ms.get("hybrid_total_ms", 0)
            + result.stage_ms.get("rrf_ms", 0)
        )
        retrieval_core_ms_list.append(core_ms)

asyncio.run(run_latency())

total_ms_list.sort()
retrieval_core_ms_list.sort()

def pct(lst, p):
    return lst[int(len(lst) * p)] if lst else 0.0

logger.info("\n--- Latency Results (50 queries) ---")
logger.info("  Full pipeline (embed→ANN→RRF→gate→total):")
logger.info("    P50 = %.1f ms", pct(total_ms_list, 0.50))
logger.info("    P70 = %.1f ms", pct(total_ms_list, 0.70))
logger.info("    P90 = %.1f ms", pct(total_ms_list, 0.90))
logger.info("    P99 = %.1f ms", pct(total_ms_list, 0.99))
logger.info("  Retrieval core only (embed+ANN+RRF, no normalize/gate overhead):")
logger.info("    P50 = %.1f ms", pct(retrieval_core_ms_list, 0.50))
logger.info("    P70 = %.1f ms", pct(retrieval_core_ms_list, 0.70))
logger.info("    P90 = %.1f ms", pct(retrieval_core_ms_list, 0.90))

p70_total = pct(total_ms_list, 0.70)
p70_core  = pct(retrieval_core_ms_list, 0.70)

TARGET_TOTAL = 200.0
TARGET_CORE  = 60.0

total_ok = p70_total <= TARGET_TOTAL
core_ok  = p70_core  <= TARGET_CORE

logger.info("\n  Budget check: total P70 %.1f ms ≤ %.0f ms → %s", p70_total, TARGET_TOTAL, "PASS ✓" if total_ok else "FAIL ✗")
logger.info("  Budget check: core  P70 %.1f ms ≤ %.0f ms → %s", p70_core,  TARGET_CORE,  "PASS ✓" if core_ok  else "WARN (embed warmup may dominate first call)")

# Save telemetry
Path("eval/results").mkdir(parents=True, exist_ok=True)
telemetry = {
    "n_queries": len(total_ms_list),
    "full_pipeline": {
        "p50_ms": round(pct(total_ms_list, 0.50), 1),
        "p70_ms": round(pct(total_ms_list, 0.70), 1),
        "p90_ms": round(pct(total_ms_list, 0.90), 1),
        "p99_ms": round(pct(total_ms_list, 0.99), 1),
        "target_200ms_met": total_ok,
    },
    "retrieval_core": {
        "p50_ms": round(pct(retrieval_core_ms_list, 0.50), 1),
        "p70_ms": round(pct(retrieval_core_ms_list, 0.70), 1),
        "p90_ms": round(pct(retrieval_core_ms_list, 0.90), 1),
        "target_60ms_met": core_ok,
    },
    "tier_distribution": tier_counts,
    "smoke_queries": results_summary,
}
with open("eval/results/phase2_latency.json", "w", encoding="utf-8") as f:
    json.dump(telemetry, f, indent=2, ensure_ascii=False)
logger.info("Telemetry saved → eval/results/phase2_latency.json")

logger.info("\n=== Phase 2 Validation COMPLETE ===")
logger.info("Next: Phase 3 — Sarvam STT + Speculative Retrieval")
