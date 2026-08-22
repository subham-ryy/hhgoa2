"""
scripts/test_uncached_routing.py
"""
import asyncio
import sys
from pathlib import Path
import pyarrow.parquet as pq
import numpy as np

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.config import settings
from src.indexing.embedder import BGEM3Embedder
from src.retrieval.pipeline import RetrievalPipeline

async def main():
    pf = pq.ParquetFile("data/hinval/validation/hinval.parquet")
    # Read rows 300 to 400 (uncached queries)
    df = pf.read_row_group(0).to_pandas().iloc[300:400]
    queries = df.to_dict(orient="records")

    embedder = BGEM3Embedder(settings.embedding_model_name, device=settings.effective_device)
    embedder.warm_up()
    pipeline = RetrievalPipeline(embedder=embedder)

    rrf_scores = []
    dense_scores = []
    tiers = []

    for q in queries:
        qtext = str(q.get("query") or q.get("Eng_Query") or "")
        ret = await pipeline.run_async(qtext, "hi")
        tiers.append(ret.tier.value)
        rrf_scores.append(ret.fused_top1_score)
        if ret.top_passages:
            dense_scores.append(ret.top_passages[0].get("dense_score", 0.0))

    print("=" * 60)
    print("UNCACHED QUERIES (Rows 300-400, N=100)")
    print("=" * 60)
    print(f"Observed Tiers: {dict(zip(*np.unique(tiers, return_counts=True)))}")
    print(f"RRF Fused Scores (compared against 0.72): Max={max(rrf_scores):.4f}, Mean={np.mean(rrf_scores):.4f}, Min={min(rrf_scores):.4f}")
    print(f"Top Passage Cosine Dense Scores         : Max={max(dense_scores):.4f}, Mean={np.mean(dense_scores):.4f}, P90={np.percentile(dense_scores, 90):.4f}, Min={min(dense_scores):.4f}")
    high_dense = sum(1 for s in dense_scores if s >= 0.72)
    print(f"Queries with Cosine Score >= 0.72 (True High Confidence): {high_dense} / {len(dense_scores)} ({high_dense/len(dense_scores)*100:.1f}%)")
    print("=" * 60)

if __name__ == "__main__":
    asyncio.run(main())
