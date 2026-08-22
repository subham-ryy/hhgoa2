"""
benchmark/run_chunking_ablation.py

Evaluates the chunking ablation:
  - Full-Suite Multi-Strategy Index (hi_passages): Strategy A/B/D adaptive token routing + Strategy G dual-language indexing + RRF hybrid fusion.
  - Strategy C Baseline Index (hi_passages_baseline_c): Naive fixed 256-token chunking (64-token overlap) on translated text + hybrid search.

Metrics computed on identical validation queries:
  1. Recall@5 (% of queries where at least one ground-truth selected passage appears in top-5)
  2. MRR (Mean Reciprocal Rank of the first ground-truth passage)
"""
from __future__ import annotations

import asyncio
import logging
import sys
import time
from pathlib import Path
import pandas as pd
import numpy as np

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
logger = logging.getLogger("chunking_ablation")

FULL_COLLECTION = "hi_passages"
BASELINE_COLLECTION = "hi_passages_baseline_c"
N_EVAL_ROWS = 200

async def search_collection(
    client: AsyncQdrantClient,
    collection_name: str,
    q_dense: list[float],
    q_sparse: dict,
    top_k: int = 20,
) -> list[dict]:
    lang_filter = Filter(must=[FieldCondition(key="language", match=MatchValue(value="hi"))])

    async def _dense():
        resp = await client.query_points(
            collection_name=collection_name,
            query=q_dense,
            using="dense",
            query_filter=lang_filter,
            limit=top_k,
            with_payload=True,
        )
        return [{"chunk_id": str(p.id), "score": p.score, "payload": p.payload or {}} for p in resp.points]

    async def _sparse():
        if not q_sparse or not q_sparse.get("indices"):
            return []
        sv = SparseVector(indices=q_sparse["indices"], values=q_sparse["values"])
        resp = await client.query_points(
            collection_name=collection_name,
            query=sv,
            using="sparse",
            query_filter=lang_filter,
            limit=top_k,
            with_payload=True,
        )
        return [{"chunk_id": str(p.id), "score": p.score, "payload": p.payload or {}} for p in resp.points]

    dense_hits, sparse_hits = await asyncio.gather(_dense(), _sparse())
    fused = reciprocal_rank_fusion(dense_hits, sparse_hits, k=60, top_n=top_k)
    return [{"chunk_id": r.chunk_id, "rrf_score": r.rrf_score, "payload": r.payload} for r in fused]

async def run_ablation():
    logger.info("=" * 60)
    logger.info("Starting Chunking Strategy Ablation Evaluation")
    logger.info("=" * 60)

    # 1. Load evaluation dataset (first 200 rows with ground-truth passages)
    df = pd.read_parquet("data/hinval/validation/hinval.parquet").head(N_EVAL_ROWS)
    rows = df.to_dict(orient="records")
    logger.info("Loaded %d evaluation rows", len(rows))

    # 2. Setup Embedder & Qdrant gRPC client
    embedder = BGEM3Embedder(settings.embedding_model_name, device=settings.effective_device)
    embedder.warm_up()
    client = AsyncQdrantClient(host=settings.qdrant_host, port=settings.qdrant_grpc_port, prefer_grpc=True)

    full_recall5_hits = []
    full_reciprocal_ranks = []
    base_recall5_hits = []
    base_reciprocal_ranks = []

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
                "answer": r.get("Answer", ""),
            })

    logger.info("Evaluating %d queries with verified ground truth ...", len(eval_queries))

    t0 = time.perf_counter()
    for idx, q in enumerate(eval_queries):
        qid = q["query_id"]
        q_norm = normalize(q["query_text"], "hi")
        emb_res = embedder.embed([q_norm], return_sparse=True)
        q_dense = emb_res.dense_vectors[0].tolist()
        q_sparse = emb_res.sparse_vectors[0] if emb_res.sparse_vectors else {}

        # Search both collections concurrently
        hits_full, hits_base = await asyncio.gather(
            search_collection(client, FULL_COLLECTION, q_dense, q_sparse, top_k=20),
            search_collection(client, BASELINE_COLLECTION, q_dense, q_sparse, top_k=20),
        )

        # ── Evaluate Full Suite ────────────────────────────────────────────────
        # A hit is relevant if parent_query_id == qid AND is_selected == True
        rank_full = None
        for r_idx, h in enumerate(hits_full):
            payload = h.get("payload", {})
            if str(payload.get("parent_query_id")) == qid and payload.get("is_selected"):
                rank_full = r_idx + 1
                break
        
        full_recall5_hits.append(1 if rank_full and rank_full <= 5 else 0)
        full_reciprocal_ranks.append(1.0 / rank_full if rank_full else 0.0)

        # ── Evaluate Baseline Strategy C ──────────────────────────────────────
        rank_base = None
        for r_idx, h in enumerate(hits_base):
            payload = h.get("payload", {})
            if str(payload.get("parent_query_id")) == qid and payload.get("is_selected"):
                rank_base = r_idx + 1
                break

        base_recall5_hits.append(1 if rank_base and rank_base <= 5 else 0)
        base_reciprocal_ranks.append(1.0 / rank_base if rank_base else 0.0)

    elapsed = time.perf_counter() - t0
    logger.info("Evaluation completed in %.1fs", elapsed)

    # Compute Aggregate Metrics
    full_r5 = np.mean(full_recall5_hits) * 100
    full_mrr = np.mean(full_reciprocal_ranks)
    base_r5 = np.mean(base_recall5_hits) * 100
    base_mrr = np.mean(base_reciprocal_ranks)

    delta_r5 = full_r5 - base_r5
    delta_mrr = full_mrr - base_mrr

    logger.info("\n" + "=" * 65)
    logger.info("CHUNKING ABLATION RESULTS (%d queries)", len(eval_queries))
    logger.info("=" * 65)
    logger.info("%-30s | %-12s | %-12s | %-8s", "Configuration", "Recall@5 (%)", "MRR", "Delta R@5")
    logger.info("-" * 65)
    logger.info("%-30s | %10.2f %% | %12.4f | %s", "Strategy C Baseline (Fixed 256)", base_r5, base_mrr, "baseline")
    logger.info("%-30s | %10.2f %% | %12.4f | %+.2f %%", "Full Suite (A/B/D + Dual G)", full_r5, full_mrr, delta_r5)
    logger.info("=" * 65)

    # Save to JSON for report integration
    out_path = Path("eval/results/chunking_ablation.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    import json
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "num_queries": len(eval_queries),
            "baseline_strategy_c": {
                "recall_at_5": round(base_r5, 2),
                "mrr": round(base_mrr, 4),
            },
            "full_suite": {
                "recall_at_5": round(full_r5, 2),
                "mrr": round(full_mrr, 4),
            },
            "delta": {
                "recall_at_5_diff": round(delta_r5, 2),
                "mrr_diff": round(delta_mrr, 4),
            }
        }, f, indent=2)
    logger.info("Saved ablation telemetry to: %s", out_path)

if __name__ == "__main__":
    asyncio.run(run_ablation())
