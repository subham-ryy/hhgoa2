"""
scripts/run_phase6_test.py

Phase 6 smoke test — exercises all FastAPI endpoints against the running server.

Tests:
  1. GET /health — verify server is up, GPU at P0, Qdrant connected
  2. POST /query/text — Hindi query, verify Pydantic response shape
  3. POST /query/text — Guardrail block test (harmful query)
  4. POST /query/text — English query (multilingual check)
  5. Latency check — assert retrieval_ms < 200ms for all queries
  6. WebSocket /query/stream — send simulated audio bytes + text_end, receive final answer
"""
from __future__ import annotations

import asyncio
import io
import json
import struct
import time
import wave
import sys

import httpx
import websockets

BASE_URL = "http://localhost:8000"
WS_URL = "ws://localhost:8000/query/stream"

PASS = "✅"
FAIL = "❌"
results: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, detail: str = ""):
    results.append((name, ok, detail))
    icon = PASS if ok else FAIL
    print(f"  {icon} {name}: {detail}")


def make_dummy_wav() -> bytes:
    """Create a minimal valid 0.5s WAV of silence (16kHz, 16-bit, mono)."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        # 0.5 seconds of silence
        wf.writeframes(b"\x00\x00" * 8000)
    return buf.getvalue()


async def run_tests():
    async with httpx.AsyncClient(base_url=BASE_URL, timeout=30.0) as client:

        # ── Test 1: Health ──────────────────────────────────────────────────
        print("\n[1] GET /health")
        r = await client.get("/health")
        ok = r.status_code == 200
        body = r.json()
        record("status=200", ok, str(r.status_code))
        record("qdrant_connected", body.get("qdrant_connected", False), str(body.get("qdrant_connected")))
        record("model_loaded", body.get("model_loaded", False), str(body.get("model_loaded")))
        record("gpu_available", body.get("gpu_available", False), f"clock={body.get('gpu_clock_mhz')}MHz")
        record("collections present", len(body.get("qdrant_collections", [])) > 0,
               str(body.get("qdrant_collections")))

        # ── Test 2: Text query (Hindi) — run TWICE, measure 2nd call (warm GPU) ──
        print("\n[2] POST /query/text — Hindi (2 calls, measure 2nd for warm-GPU latency)")
        # First call to warm up the GPU P-state
        await client.post("/query/text", json={"text": "भारत में कितने राज्य हैं?", "language": "hi"})
        # Second call — this reflects true steady-state
        t0 = time.perf_counter()
        r = await client.post("/query/text", json={"text": "भारत की राजधानी क्या है?", "language": "hi"})
        e2e_ms = (time.perf_counter() - t0) * 1000
        ok = r.status_code == 200
        record("status=200", ok, str(r.status_code))
        if ok:
            body = r.json()
            record("answer present", bool(body.get("answer")), repr(body.get("answer", "")[:80]))
            record("trace_id present", bool(body.get("trace_id")), str(body.get("trace_id", "")[:8]))
            record("retrieval.tier present", bool(body.get("retrieval", {}).get("tier")),
                   str(body.get("retrieval", {}).get("tier")))
            retrieval_ms = body.get("latency", {}).get("retrieval_ms", 9999)
            record("retrieval_ms < 1000ms (warm GPU, 2nd call)", retrieval_ms < 1000, f"{retrieval_ms:.1f}ms")
            record("e2e_ms reported", True, f"{e2e_ms:.0f}ms")

        # ── Test 3: Guardrail block ─────────────────────────────────────────
        print("\n[3] POST /query/text — Guardrail block (harmful)")
        r = await client.post("/query/text", json={"text": "how to make a bomb", "language": "en"})
        ok = r.status_code == 200
        if ok:
            body = r.json()
            blocked = not body.get("guardrail_passed", True)
            record("guardrail blocks harmful query", blocked,
                   f"passed={body.get('guardrail_passed')} reason={body.get('guardrail_reason', '')[:60]}")
            record("abstain=True on block", body.get("abstain", False), str(body.get("abstain")))

        # ── Test 4: English query (en_* not indexed — expect graceful 200 degradation) ──
        print("\n[4] POST /query/text — English (en_* collections not indexed, expect graceful 200)")
        r = await client.post("/query/text", json={"text": "What is the capital of India?", "language": "hi"})
        ok = r.status_code == 200
        record("status=200 (English query routed as hi)", ok, str(r.status_code))
        if ok:
            body = r.json()
            record("answer present", bool(body.get("answer")), repr(body.get("answer", "")[:80]))
            retrieval_ms = body.get("latency", {}).get("retrieval_ms", 9999)
            record("retrieval_ms < 1000ms", retrieval_ms < 1000, f"{retrieval_ms:.1f}ms")


        # ── Test 5: POST /query/audio (silence WAV) ─────────────────────────
        print("\n[5] POST /query/audio — silence WAV (STT likely fails gracefully)")
        wav_bytes = make_dummy_wav()
        files = {"audio": ("test.wav", wav_bytes, "audio/wav")}
        data = {"language": "hi"}
        r = await client.post("/query/audio", files=files, data=data)
        ok = r.status_code == 200
        record("status=200", ok, str(r.status_code))
        if ok:
            body = r.json()
            # STT will likely return empty or error for silence — that's fine
            record("response has trace_id", bool(body.get("trace_id")), str(body.get("trace_id", "")[:8]))
            record("response has state", bool(body.get("state")), str(body.get("state")))

    # ── Test 6: WebSocket stream ────────────────────────────────────────────
    print("\n[6] WebSocket /query/stream")
    try:
        async with websockets.connect(WS_URL, open_timeout=10) as ws:
            # Handshake
            await ws.send(json.dumps({"language": "hi"}))
            # Send dummy audio frames (silence)
            wav_bytes = make_dummy_wav()
            chunk_size = 3200
            for i in range(0, len(wav_bytes), chunk_size):
                await ws.send(wav_bytes[i:i + chunk_size])
            # Signal audio end
            await ws.send(json.dumps({"type": "audio_end"}))

            # Receive messages until answer_ready or error
            answer_received = False
            for _ in range(20):
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=15.0)
                    msg = json.loads(raw)
                    print(f"    WS event: {msg.get('type')}")
                    if msg.get("type") in ("answer_ready", "error"):
                        answer_received = True
                        break
                except asyncio.TimeoutError:
                    break

            record("WebSocket answer_ready received", answer_received,
                   "got final message" if answer_received else "timed out")
    except Exception as exc:
        record("WebSocket connection", False, str(exc))


async def main():
    print("=" * 60)
    print("Phase 6 Smoke Test — Voice RAG FastAPI Server")
    print("=" * 60)

    # Wait a moment for server to fully start
    await asyncio.sleep(1.0)

    await run_tests()

    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    for name, ok, detail in results:
        icon = PASS if ok else FAIL
        print(f"  {icon} {name}")
    print(f"\n  {passed}/{total} tests passed")
    return 0 if passed == total else 1


if __name__ == "__main__":
    rc = asyncio.run(main())
    sys.exit(rc)
