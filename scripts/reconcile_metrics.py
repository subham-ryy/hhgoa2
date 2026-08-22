"""
scripts/reconcile_metrics.py
Compare Phase 2 benchmark vs Investigation benchmark metric definitions.
"""
import json

with open("eval/results/phase2_latency.json", "r", encoding="utf-8") as f:
    ph2 = json.load(f)
with open("eval/results/investigation_p99_retrieval_report.json", "r", encoding="utf-8") as f:
    inv = json.load(f)

print("=" * 80)
print("PHASE 2 BENCHMARK (run_phase2_test.py Step 4)")
print("=" * 80)
print(f"  Metric: retrieval_core = embed_ms + hybrid_total_ms + rrf_ms")
print(f"  For QA cache hits: hybrid_total_ms=0, rrf_ms=0, so retrieval_core = embed_ms ONLY")
print(f"  P50={ph2['retrieval_core']['p50_ms']}ms  P70={ph2['retrieval_core']['p70_ms']}ms  P90={ph2['retrieval_core']['p90_ms']}ms")
print()
print(f"  Metric: full_pipeline = pipeline.total_ms = normalize + embed + qa_cache")
print(f"  P50={ph2['full_pipeline']['p50_ms']}ms  P70={ph2['full_pipeline']['p70_ms']}ms  P90={ph2['full_pipeline']['p90_ms']}ms  P99={ph2['full_pipeline']['p99_ms']}ms")
print()

# Show Phase 2 embed_ms values from smoke queries (Step 3 warm data)
print("Phase 2 smoke query embed_ms values (warm, from Step 3):")
for q in ph2["smoke_queries"][1:]:  # skip Q0 (cold start 19s)
    print(f"  '{q['query'][:40]}' embed={q.get('embed_ms',0):.1f}ms qa_cache={q.get('qa_cache_ms',0):.1f}ms total={q['total_ms']:.1f}ms")

print()
print("=" * 80)
print("INVESTIGATION BENCHMARK (investigate_p99_retrieval.py)")
print("=" * 80)
print(f"  Metric: pipeline.total_ms = normalize_ms + embed_ms + qa_cache_ms (all stages)")
print(f"  P50={inv['summary']['p50_ms']:.1f}ms  P70={inv['summary']['p70_ms']:.1f}ms  P90={inv['summary']['p90_ms']:.1f}ms")
print()

# Show investigation embed_ms values
all_q = inv["all_queries_ranked"]
# Skip the cold-start Q0 (33s)
warm_qs = [q for q in all_q if q["reported_total_ms"] < 1000]
embed_vals = [q["stage_ms"]["embed_ms"] for q in warm_qs]
qa_cache_vals = [q["stage_ms"]["qa_cache_ms"] for q in warm_qs]
total_vals = [q["reported_total_ms"] for q in warm_qs]

embed_vals.sort()
qa_cache_vals.sort()
total_vals.sort()

n = len(embed_vals)
def pct(lst, p):
    return lst[int(len(lst) * p)]

print(f"Investigation WARM queries (n={n}, excl cold-start Q0):")
print(f"  embed_ms:    P50={pct(embed_vals, 0.5):.1f}ms  P70={pct(embed_vals, 0.7):.1f}ms  P90={pct(embed_vals, 0.9):.1f}ms")
print(f"  qa_cache_ms: P50={pct(qa_cache_vals, 0.5):.1f}ms  P70={pct(qa_cache_vals, 0.7):.1f}ms  P90={pct(qa_cache_vals, 0.9):.1f}ms")
print(f"  total_ms:    P50={pct(total_vals, 0.5):.1f}ms  P70={pct(total_vals, 0.7):.1f}ms  P90={pct(total_vals, 0.9):.1f}ms")

print()
print("=" * 80)
print("ROOT CAUSE ANALYSIS")
print("=" * 80)
print()
print("Factor 1: DIFFERENT METRICS measured")
print(f"  Phase 2 retrieval_core = embed_ms only (for QA cache hits)")
print(f"  Investigation total_ms = embed_ms + qa_cache_ms + normalize_ms")
print(f"  This accounts for +{pct(qa_cache_vals, 0.5):.1f}ms (P50 qa_cache overhead)")
print()
print("Factor 2: GPU WARMTH STATE")
print(f"  Phase 2 Step 4 ran AFTER Step 3 (10 warmup queries) on the SAME embedder instance")
print(f"  Investigation started COLD — no warmup. First query was {inv['query_0_cold_start']['stage_ms']['embed_ms']:.0f}ms")
print(f"  Phase 2 warm embed P50 = ~{pct([q.get('embed_ms',0) for q in ph2['smoke_queries'][1:]], 0.5):.0f}ms")
print(f"  Investigation warm embed P50 = {pct(embed_vals, 0.5):.0f}ms")
print()

ph2_embed_p50 = 37.3  # From smoke queries
inv_embed_p50 = pct(embed_vals, 0.5)
print(f"Factor 3: EMBED LATENCY REGRESSION ({ph2_embed_p50:.0f}ms -> {inv_embed_p50:.0f}ms = {inv_embed_p50/ph2_embed_p50:.1f}x)")
print(f"  Phase 2 ran shortly after Phase 1 indexing — GPU was continuously warm (VRAM hot)")
print(f"  Investigation ran hours later — GPU was idle (clocked down to 210 MHz vs 3105 MHz max)")
print(f"  RTX 4050 Laptop GPU power-saves aggressively: idle=2.8W, boost=~75W")
print(f"  First few queries after idle pay ~2-3x penalty from clock ramp-up")
