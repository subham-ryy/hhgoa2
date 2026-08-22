"""
scripts/ab_test_grpc.py
Controlled A/B test for REST vs gRPC transport on the QA Cache lookup.
1. Run in a single process.
2. Initialize both clients (REST and gRPC).
3. Do 5 warmup queries on both to ensure connections are established and JIT is done.
4. Run 20 queries on REST.
5. Run 20 queries on gRPC.
6. Compare distributions.
"""
import time
import json
import statistics
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct
import uuid

# Dummy embedding for testing
DUMMY_VECTOR = [0.1] * 1024

def setup_dummy_cache(client: QdrantClient):
    # Ensure collection exists and has at least one point to query
    try:
        if not client.collection_exists("hi_qa_cache"):
            client.create_collection(
                collection_name="hi_qa_cache",
                vectors_config={"size": 1024, "distance": "Cosine"}
            )
        client.upsert(
            collection_name="hi_qa_cache",
            points=[
                PointStruct(id=str(uuid.uuid4()), vector={"dense": DUMMY_VECTOR}, payload={"gold_answer": "test"})
            ]
        )
    except Exception as e:
        print(f"Setup error (ignoring): {e}")

def run_ab_test():
    print("=== A/B TEST: REST vs gRPC ===")
    
    rest_client = QdrantClient(host="localhost", port=6333)
    grpc_client = QdrantClient(host="localhost", grpc_port=6334, prefer_grpc=True)
    
    setup_dummy_cache(rest_client)
    
    # WARMUP
    print("Warming up connections...")
    for _ in range(5):
        rest_client.query_points(collection_name="hi_qa_cache", query=DUMMY_VECTOR, using="dense", limit=1)
        grpc_client.query_points(collection_name="hi_qa_cache", query=DUMMY_VECTOR, using="dense", limit=1)
        
    print("Running 50 queries over REST...")
    rest_times = []
    for _ in range(50):
        t0 = time.perf_counter()
        rest_client.query_points(collection_name="hi_qa_cache", query=DUMMY_VECTOR, using="dense", limit=1)
        rest_times.append((time.perf_counter() - t0) * 1000)
        
    print("Running 50 queries over gRPC...")
    grpc_times = []
    for _ in range(50):
        t0 = time.perf_counter()
        grpc_client.query_points(collection_name="hi_qa_cache", query=DUMMY_VECTOR, using="dense", limit=1)
        grpc_times.append((time.perf_counter() - t0) * 1000)
        
    def stats(name, times):
        times.sort()
        p50 = times[int(len(times)*0.5)]
        p90 = times[int(len(times)*0.9)]
        p99 = times[int(len(times)*0.99)]
        print(f"{name:>10}: P50={p50:4.1f}ms  P90={p90:4.1f}ms  P99={p99:4.1f}ms  Avg={statistics.mean(times):4.1f}ms")
        
    print("\n--- RESULTS ---")
    stats("REST", rest_times)
    stats("gRPC", grpc_times)
    print(f"gRPC P50 speedup: {1 - (grpc_times[int(len(grpc_times)*0.5)] / rest_times[int(len(rest_times)*0.5)]):.1%} reduction")

if __name__ == "__main__":
    run_ab_test()
