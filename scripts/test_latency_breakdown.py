import asyncio
import sys
import time
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.indexing.embedder import BGEM3Embedder
from src.retrieval.pipeline import RetrievalPipeline
from src.config import settings

def benchmark_embedder():
    print("=" * 60)
    print("EMBEDDER BENCHMARK")
    print("=" * 60)
    embedder = BGEM3Embedder(settings.embedding_model_name, device=settings.effective_device)
    embedder.warm_up()

    queries = [
        "भारत का राजधानी क्या है?",
        "ताजमहल कहाँ स्थित है?",
        "महाराष्ट्र की राजधानी क्या है?",
        "चंद्रयान-3 कब लॉन्च हुआ?",
    ]

    print("\n[1] Testing Dense + Sparse encoding (current):")
    for q in queries:
        t0 = time.perf_counter()
        res = embedder.embed([q], return_dense=True, return_sparse=True)
        ms = (time.perf_counter() - t0) * 1000
        print(f"  Query: '{q[:25]}...' -> {ms:.2f} ms")

    print("\n[2] Testing Dense-ONLY encoding (no sparse head):")
    for q in queries:
        t0 = time.perf_counter()
        res = embedder.embed([q], return_dense=True, return_sparse=False)
        ms = (time.perf_counter() - t0) * 1000
        print(f"  Query: '{q[:25]}...' -> {ms:.2f} ms")

    print("\n[3] Testing 10 sequential calls (Dense + Sparse):")
    times = []
    for _ in range(10):
        t0 = time.perf_counter()
        res = embedder.embed(["भारत का राजधानी क्या है?"], return_dense=True, return_sparse=True)
        ms = (time.perf_counter() - t0) * 1000
        times.append(ms)
    print(f"  Min: {min(times):.2f}ms | Avg: {sum(times)/len(times):.2f}ms | P50: {sorted(times)[5]:.2f}ms | Max: {max(times):.2f}ms")

async def benchmark_pipeline():
    print("\n" + "=" * 60)
    print("PIPELINE END-TO-END BENCHMARK")
    print("=" * 60)
    embedder = BGEM3Embedder(settings.embedding_model_name, device=settings.effective_device)
    pipeline = RetrievalPipeline(embedder, settings.qdrant_host, settings.qdrant_port, settings.qdrant_grpc_port)

    # Warmup pipeline
    await pipeline.run_async("warmup", "hi")

    queries = [
        "भारत का राजधानी क्या है?",
        "ताजमहल कहाँ स्थित है?",
        "महाराष्ट्र की राजधानी क्या है?",
        "चंद्रयान-3 कब लॉन्च हुआ?",
    ]

    for q in queries:
        res = await pipeline.run_async(q, "hi")
        print(f"\nQuery: '{q}'")
        print(f"  Total Retrieval: {res.total_ms:.2f} ms")
        print(f"  Breakdown: {res.stage_ms}")

if __name__ == "__main__":
    benchmark_embedder()
    asyncio.run(benchmark_pipeline())
