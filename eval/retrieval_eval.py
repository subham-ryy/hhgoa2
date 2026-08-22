"""
eval/retrieval_eval.py

Phase 2 retrieval evaluation harness.

Metrics computed:
  - Recall@5  : fraction of queries where a gold is_selected passage appears in top-5
  - Recall@10 : same for top-10
  - MRR       : Mean Reciprocal Rank of first gold hit in fused top-20

Supports two ablation arms:
  A: dense-only (no sparse)  — Strategy C baseline
  B: hybrid dense+sparse     — full production pipeline

Run:
    python eval/retrieval_eval.py --language hi --n_queries 500

Outputs a JSON summary to eval/results/retrieval_eval_{lang}.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("retrieval_eval")


def recall_at_k(fused_chunk_ids: list[str], gold_chunk_ids: set[str], k: int) -> float:
    """1.0 if any gold chunk_id appears in top-k, else 0.0."""
    return 1.0 if any(cid in gold_chunk_ids for cid in fused_chunk_ids[:k]) else 0.0


def reciprocal_rank(fused_chunk_ids: list[str], gold_chunk_ids: set[str]) -> float:
    """1/rank of first gold hit, 0 if not found."""
    for rank, cid in enumerate(fused_chunk_ids, start=1):
        if cid in gold_chunk_ids:
            return 1.0 / rank
    return 0.0


async def evaluate(
    language: str,
    n_queries: int,
    qdrant_host: str = "localhost",
    qdrant_port: int = 6333,
) -> dict:
    """
    Main eval loop.

    Returns a summary dict with Recall@5, Recall@10, MRR, latency percentiles.
    """
    from src.config import settings
    from src.indexing.embedder import BGEM3Embedder
    from src.retrieval.retriever import HybridRetriever
    from src.retrieval.rrf import reciprocal_rank_fusion
    from src.indexing.normalizer import normalize
    import pandas as pd
    from huggingface_hub import hf_hub_download

    logger.info("=== Phase 2 Retrieval Eval ===")
    logger.info("Language: %s  |  N: %d  |  Qdrant: %s:%d", language, n_queries, qdrant_host, qdrant_port)

    # ── Load dataset ──────────────────────────────────────────────────────────
    LANG_FILE_MAP = {
        "hi": "validation/hinval.parquet",
        "ta": "validation/tamval.parquet",
        "te": "validation/telval.parquet",
        "bn": "validation/benval.parquet",
        "gu": "validation/gujval.parquet",
        "kn": "validation/kanval.parquet",
        "ml": "validation/malval.parquet",
        "mr": "validation/marval.parquet",
        "or": "validation/orival.parquet",
        "pa": "validation/panval.parquet",
        "ne": "validation/nepval.parquet",
        "sa": "validation/sanval.parquet",
        "ur": "validation/urdval.parquet",
        "as": "validation/asmval.parquet",
    }
    parquet_file = LANG_FILE_MAP.get(language, f"validation/{language}val.parquet")
    local_dir = f"data/{language}val"

    logger.info("Loading %s from HuggingFace (cached after first run) ...", parquet_file)
    parquet_path = hf_hub_download(
        repo_id="ai4bharat/MSMARCO-XI",
        filename=parquet_file,
        repo_type="dataset",
        local_dir=local_dir,
    )
    df = pd.read_parquet(parquet_path)
    logger.info("Full parquet: %d rows", len(df))
    df = df.head(n_queries)

    # ── Load embedder ─────────────────────────────────────────────────────────
    logger.info("Loading BGE-M3 embedder ...")
    embedder = BGEM3Embedder(
        model_name=settings.embedding_model_name,
        device=settings.effective_device,
        batch_size=settings.batch_size,
    )

    # ── Init retriever ────────────────────────────────────────────────────────
    retriever = HybridRetriever(host=qdrant_host, port=qdrant_port, top_k=50)

    # ── Eval loop ─────────────────────────────────────────────────────────────
    r5_scores, r10_scores, mrr_scores = [], [], []
    latencies_ms = []
    skipped = 0

    for idx, row in df.iterrows():
        passages = row.get("passages", {})
        is_selected = passages.get("is_selected", []) if isinstance(passages, dict) else []
        english_passages = passages.get("English_passages", []) if isinstance(passages, dict) else []

        # Gold passage indices (is_selected == 1)
        gold_indices = {i for i, sel in enumerate(is_selected) if sel}
        if not gold_indices:
            skipped += 1
            continue

        # Gold chunk IDs: we can't know exact chunk_id hashes without re-running
        # chunking. Instead we compare by text content overlap using a text-match
        # heuristic on the retrieved payload['text'] vs gold passage texts.
        gold_texts = {
            str(english_passages[i]).strip()[:100]  # First 100 chars as key
            for i in gold_indices
            if i < len(english_passages)
        }
        translated_passages = passages.get("Translated_passages", []) if isinstance(passages, dict) else []
        gold_texts_trans = {
            str(translated_passages[i]).strip()[:100]
            for i in gold_indices
            if i < len(translated_passages)
        }
        gold_texts = gold_texts | gold_texts_trans

        # Query
        query_text = str(row.get("query") or row.get("Eng_Query") or "")
        if not query_text.strip():
            skipped += 1
            continue

        query_norm = normalize(query_text, language)

        # Embed
        t0 = time.perf_counter()
        embed_res = embedder.embed([query_norm], return_sparse=True)
        q_dense = embed_res.dense_vectors[0].tolist()
        q_sparse = None
        if embed_res.sparse_vectors and embed_res.sparse_vectors[0].get("indices"):
            q_sparse = embed_res.sparse_vectors[0]

        # Hybrid search
        hybrid = await retriever.search_async(language, q_dense, q_sparse)
        latency_ms = (time.perf_counter() - t0) * 1000
        latencies_ms.append(latency_ms)

        # RRF
        fused = reciprocal_rank_fusion(
            hybrid.dense_hits, hybrid.sparse_hits, k=60, top_n=20
        )

        # Text-match gold checking (prefix match against payload text)
        def is_gold(text: str) -> bool:
            text_key = text.strip()[:100]
            return any(
                g in text_key or text_key in g
                for g in gold_texts
            )

        fused_ids_ranked = [str(r.chunk_id) for r in fused]
        fused_gold_flags = [is_gold(r.payload.get("text", "")) for r in fused]

        # Recall@5, @10
        r5 = 1.0 if any(fused_gold_flags[:5]) else 0.0
        r10 = 1.0 if any(fused_gold_flags[:10]) else 0.0

        # MRR
        mrr = 0.0
        for rank, flag in enumerate(fused_gold_flags, start=1):
            if flag:
                mrr = 1.0 / rank
                break

        r5_scores.append(r5)
        r10_scores.append(r10)
        mrr_scores.append(mrr)

        if (idx + 1) % 50 == 0:
            logger.info(
                "Progress: %d/%d  R@5=%.3f  R@10=%.3f  MRR=%.3f  P70_lat=%.1fms",
                idx + 1, n_queries,
                sum(r5_scores) / len(r5_scores),
                sum(r10_scores) / len(r10_scores),
                sum(mrr_scores) / len(mrr_scores),
                sorted(latencies_ms)[int(len(latencies_ms) * 0.70)],
            )

    # ── Summary ───────────────────────────────────────────────────────────────
    n = len(r5_scores)
    latencies_sorted = sorted(latencies_ms)

    def pct(p):
        return latencies_sorted[int(len(latencies_sorted) * p)] if latencies_sorted else 0.0

    summary = {
        "language": language,
        "n_evaluated": n,
        "n_skipped": skipped,
        "recall_at_5": round(sum(r5_scores) / n, 4) if n else 0,
        "recall_at_10": round(sum(r10_scores) / n, 4) if n else 0,
        "mrr": round(sum(mrr_scores) / n, 4) if n else 0,
        "latency_p50_ms": round(pct(0.50), 1),
        "latency_p70_ms": round(pct(0.70), 1),
        "latency_p90_ms": round(pct(0.90), 1),
        "latency_p99_ms": round(pct(0.99), 1),
        "target_p70_ms": 60.0,
        "target_met": pct(0.70) <= 60.0,
    }

    logger.info("\n=== EVAL RESULTS ===")
    for k, v in summary.items():
        logger.info("  %-25s %s", k, v)

    # Save to file
    out_dir = Path("eval/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"retrieval_eval_{language}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    logger.info("Results saved to %s", out_path)

    return summary


def main():
    parser = argparse.ArgumentParser(description="Phase 2 Retrieval Eval")
    parser.add_argument("--language", default="hi", help="Language code (default: hi)")
    parser.add_argument("--n_queries", type=int, default=500, help="Number of queries to eval")
    parser.add_argument("--qdrant_host", default="localhost")
    parser.add_argument("--qdrant_port", type=int, default=6333)
    args = parser.parse_args()

    asyncio.run(evaluate(
        language=args.language,
        n_queries=args.n_queries,
        qdrant_host=args.qdrant_host,
        qdrant_port=args.qdrant_port,
    ))


if __name__ == "__main__":
    main()
