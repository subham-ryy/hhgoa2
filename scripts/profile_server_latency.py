import requests
import statistics
import time

queries = [
    "भारत की राजधानी क्या है?",
    "ताजमहल कहाँ स्थित है?",
    "महाराष्ट्र की राजधानी क्या है?",
    "चंद्रयान-3 कब लॉन्च हुआ?",
    "कर्नाटक की राजधानी क्या है?",
    "भारत का राष्ट्रीय पशु क्या है?",
    "इसरो (ISRO) क्या है और इसका मुख्यालय कहाँ है?",
    "भारत का संविधान कब लागू हुआ?",
]

print("=" * 75)
print("SERVER LATENCY PROFILE (16 TEST QUERIES)")
print("=" * 75)

retrieval_times = []
embed_times = []
cache_times = []
total_times = []

# Warmup 1 call
requests.post("http://127.0.0.1:8000/query/text", json={"text": "warmup", "language": "hi"})

for idx, q in enumerate(queries * 2, 1):
    resp = requests.post("http://127.0.0.1:8000/query/text", json={"text": q, "language": "hi"})
    data = resp.json()
    lat = data.get("latency", {})
    breakdown = lat.get("retrieval_stage_breakdown", {})

    ret_ms = lat.get("retrieval_ms", 0)
    emb_ms = breakdown.get("embed_ms", 0)
    cac_ms = breakdown.get("qa_cache_ms", 0)
    tot_ms = lat.get("total_ms", 0)

    retrieval_times.append(ret_ms)
    embed_times.append(emb_ms)
    cache_times.append(cac_ms)
    total_times.append(tot_ms)

    ans = data.get("answer", "")[:45]
    print(f"[{idx:02d}] Embed: {emb_ms:5.1f}ms | Cache: {cac_ms:4.1f}ms | Ret: {ret_ms:5.1f}ms | Total: {tot_ms:5.1f}ms | {q[:28]:28s} -> {ans}")

print("=" * 75)
print("STATISTICAL SUMMARY:")
print(f"  • Embed Time      : Min={min(embed_times):.1f}ms | P50={statistics.median(embed_times):.1f}ms | Mean={statistics.mean(embed_times):.1f}ms | P95={sorted(embed_times)[int(len(embed_times)*0.95)]:.1f}ms | Max={max(embed_times):.1f}ms")
print(f"  • QA Cache Time   : Min={min(cache_times):.1f}ms | P50={statistics.median(cache_times):.1f}ms | Mean={statistics.mean(cache_times):.1f}ms | P95={sorted(cache_times)[int(len(cache_times)*0.95)]:.1f}ms | Max={max(cache_times):.1f}ms")
print(f"  • Retrieval Core  : Min={min(retrieval_times):.1f}ms | P50={statistics.median(retrieval_times):.1f}ms | Mean={statistics.mean(retrieval_times):.1f}ms | P95={sorted(retrieval_times)[int(len(retrieval_times)*0.95)]:.1f}ms | Max={max(retrieval_times):.1f}ms")
print(f"  • E2E Total       : Min={min(total_times):.1f}ms | P50={statistics.median(total_times):.1f}ms | Mean={statistics.mean(total_times):.1f}ms | P95={sorted(total_times)[int(len(total_times)*0.95)]:.1f}ms | Max={max(total_times):.1f}ms")
print("=" * 75)
