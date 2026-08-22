"""
scripts/diagnose_embed_latency.py

Controlled experiment to isolate the root cause of embed_ms regression:
  1. Check GPU clock state BEFORE any work
  2. Run 5 "ramp" queries and track per-query embed_ms (to see clock ramp curve)
  3. Run 20 "steady-state" queries after ramp
  4. Check GPU clock state AFTER warmup
  5. Show the exact clock ramp trajectory

This will tell us whether the 37ms->106ms regression is:
  (a) GPU power-state / clock ramp (recoverable with warmup)
  (b) VRAM fragmentation / memory pressure
  (c) Something else
"""
import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import settings
from src.indexing.embedder import BGEM3Embedder

DUMMY_TEXTS = [
    "यह एक परीक्षण वाक्य है।",
    "भारत की राजधानी नई दिल्ली है।",
    "चंद्रयान तीन मिशन सफल रहा।",
    "कृत्रिम बुद्धिमत्ता का भविष्य उज्ज्वल है।",
    "गंगा नदी भारत की सबसे पवित्र नदी है।",
]

def get_gpu_clocks():
    """Get current GPU SM clock and power draw."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=clocks.current.sm,clocks.max.sm,power.draw,temperature.gpu,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5
        )
        parts = result.stdout.strip().split(", ")
        return {
            "sm_clock_mhz": int(parts[0]),
            "sm_max_mhz": int(parts[1]),
            "power_w": float(parts[2]),
            "temp_c": int(parts[3]),
            "util_pct": int(parts[4]),
        }
    except Exception as e:
        return {"error": str(e)}


def main():
    print("=" * 80)
    print("GPU CLOCK RAMP & EMBED LATENCY DIAGNOSIS")
    print("=" * 80)

    # Step 1: Check GPU state BEFORE any work
    gpu_before = get_gpu_clocks()
    print(f"\n[BEFORE] GPU state: {gpu_before}")
    
    # Step 2: Load embedder (model load, not inference)
    print("\nLoading BGE-M3 embedder...")
    t_load = time.perf_counter()
    embedder = BGEM3Embedder(
        model_name=settings.embedding_model_name,
        device=settings.effective_device,
        batch_size=settings.batch_size,
    )
    # Force load
    embedder._load()
    load_ms = (time.perf_counter() - t_load) * 1000
    print(f"Model loaded in {load_ms:.0f}ms")

    gpu_after_load = get_gpu_clocks()
    print(f"[AFTER LOAD] GPU state: {gpu_after_load}")

    # Step 3: Run 25 sequential single-query embeds, tracking each
    print("\n--- Running 25 sequential embed calls (single query each) ---")
    embed_timings = []
    for i in range(25):
        text = DUMMY_TEXTS[i % len(DUMMY_TEXTS)]
        t0 = time.perf_counter()
        embedder.embed([text], return_sparse=True)
        ms = (time.perf_counter() - t0) * 1000
        embed_timings.append(ms)

        # Check GPU clocks at specific points
        if i in [0, 1, 2, 4, 9, 14, 24]:
            gpu = get_gpu_clocks()
            print(f"  Query {i:02d}: embed={ms:.1f}ms  GPU_clock={gpu.get('sm_clock_mhz', '?')}MHz  power={gpu.get('power_w', '?')}W  temp={gpu.get('temp_c', '?')}C")
        else:
            print(f"  Query {i:02d}: embed={ms:.1f}ms")

    # Step 4: Summary
    gpu_after_warm = get_gpu_clocks()
    print(f"\n[AFTER 25 QUERIES] GPU state: {gpu_after_warm}")

    ramp_phase = embed_timings[:5]
    steady_phase = embed_timings[5:]

    print(f"\n--- RESULTS ---")
    print(f"Ramp phase (Q0-Q4):   avg={sum(ramp_phase)/len(ramp_phase):.1f}ms  min={min(ramp_phase):.1f}ms  max={max(ramp_phase):.1f}ms")
    print(f"Steady phase (Q5-Q24): avg={sum(steady_phase)/len(steady_phase):.1f}ms  min={min(steady_phase):.1f}ms  max={max(steady_phase):.1f}ms")
    print(f"Ramp/Steady ratio: {sum(ramp_phase)/len(ramp_phase) / (sum(steady_phase)/len(steady_phase)):.2f}x")
    print(f"\nClock ramp: {gpu_before.get('sm_clock_mhz', '?')}MHz -> {gpu_after_warm.get('sm_clock_mhz', '?')}MHz")
    print(f"Power ramp: {gpu_before.get('power_w', '?')}W -> {gpu_after_warm.get('power_w', '?')}W")

    # Save
    report = {
        "gpu_before": gpu_before,
        "gpu_after_load": gpu_after_load,
        "gpu_after_warm": gpu_after_warm,
        "embed_timings_ms": [round(t, 2) for t in embed_timings],
        "ramp_avg_ms": round(sum(ramp_phase)/len(ramp_phase), 2),
        "steady_avg_ms": round(sum(steady_phase)/len(steady_phase), 2),
    }
    out = Path("eval/results/embed_clock_ramp_diagnosis.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nReport saved to {out}")


if __name__ == "__main__":
    main()
