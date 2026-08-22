"""
scripts/investigate_issues.py
1. Analyze Q0-Q4 from the investigation run.
2. Re-run benchmark to get per-query stats to explain the P99 227ms.
"""
import json
import asyncio
from pathlib import Path
import sys
import pandas as pd
import time
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.config import settings
from src.indexing.embedder import BGEM3Embedder
from src.retrieval.pipeline import RetrievalPipeline, ConfidenceTier
from qdrant_client import AsyncQdrantClient

def analyze_q1_q4():
    print("=== ISSUE 1: Investigation Q0-Q4 Anomaly ===")
    with open('eval/results/investigation_p99_retrieval_report.json', 'r', encoding='utf-8') as f:
        inv = json.load(f)
    qs = sorted(inv['all_queries_ranked'], key=lambda x: x['query_idx'])
    for q in qs[:6]:
        stages = q['stage_ms']
        print(f"  Q{q['query_idx']}: total={q['reported_total_ms']:.1f}ms  embed={stages.get('embed_ms', 0):.1f}ms")

async def analyze_p99():
    print("\n=== ISSUE 3: P99 227ms Analysis ===")
    embedder = BGEM3Embedder(
        model_name=settings.embedding_model_name,
        device=settings.effective_device,
        batch_size=settings.batch_size,
    )
    embedder.warm_up()
    
    pipeline = RetrievalPipeline(
        embedder=embedder,
        qdrant_host=settings.qdrant_host,
        qdrant_port=settings.qdrant_port,
        qdrant_grpc_port=settings.qdrant_grpc_port,
    )
    
    parquet_path = "data/hinval/validation/hinval.parquet"
    df = pd.read_parquet(parquet_path, columns=["query", "Eng_Query", "query_type"]).head(50)
    
    queries = []
    for idx, row in df.iterrows():
        query_text = str(row.get("query") or row.get("Eng_Query") or "")
        if not query_text.strip():
            continue
        res = await pipeline.run_async(query_text, "hi")
        queries.append({
            "idx": idx,
            "total_ms": res.total_ms,
            "reranked": res.reranked,
            "tier": res.tier.value,
            "stage_ms": res.stage_ms
        })
        
    queries.sort(key=lambda x: x["total_ms"])
    
    reranked = [q for q in queries if q["reranked"]]
    non_reranked = [q for q in queries if not q["reranked"]]
    
    def pct(lst, p):
        s = sorted([q["total_ms"] for q in lst])
        return s[int(len(s) * p)] if s else 0.0
        
    print(f"Total queries: {len(queries)}")
    print(f"Reranked queries (Tier BORDERLINE): {len(reranked)}")
    print(f"Non-reranked queries: {len(non_reranked)}")
    print()
    print("Non-reranked P90:", pct(non_reranked, 0.90))
    print("Non-reranked P99:", pct(non_reranked, 0.99))
    print()
    if reranked:
        print("Reranked P90:", pct(reranked, 0.90))
        print("Reranked P99:", pct(reranked, 0.99))
    
    print("\nTop 5 slowest queries:")
    for q in queries[-5:]:
        print(f"  Q{q['idx']}: total={q['total_ms']:.1f}ms  tier={q['tier']}  rerank={q['reranked']}  rerank_ms={q['stage_ms'].get('rerank_ms', 0):.1f}ms")

if __name__ == "__main__":
    analyze_q1_q4()
    asyncio.run(analyze_p99())
