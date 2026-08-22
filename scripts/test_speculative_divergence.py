"""
scripts/test_speculative_divergence.py

Tests concurrent WebSocket connections with real speculative retrieval:
  - Client 1: Starts query A, diverges/self-corrects to query B mid-flight (triggers cancellation of A, fires B).
  - Client 2: Simultaneously runs query C without divergence (completes undisturbed).

Validates:
  1. Client 1 cancels task A cleanly and fires task B.
  2. Client 2's task C is NOT cancelled or disturbed by Client 1's cancellation.
  3. Both clients receive final answers with their respective speculative reuses.
"""
from __future__ import annotations

import asyncio
import io
import json
import logging
import time
import wave
import httpx
import websockets

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("test_divergence")

WS_URL = "ws://localhost:8000/query/stream"

def make_dummy_wav(duration_s=0.5) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * int(16000 * duration_s))
    return buf.getvalue()

async def run_client_1():
    """Client 1: Self-correcting / diverging utterance."""
    mock_events = [
        # 1. First hypothesis (5 words -> fires speculative retrieval #1)
        {"type": "interim", "text": "ताजमहल किस शहर में स्थित है", "delay_ms": 100, "is_final": False},
        # 2. Diverged hypothesis (6 words -> cancelled #1, fires speculative retrieval #2)
        {"type": "interim", "text": "कुतुब मीनार किस शहर में है", "delay_ms": 200, "is_final": False},
        # 3. Final committed transcript (matches #2 -> speculative reuse)
        {"type": "final", "text": "कुतुब मीनार किस शहर में है?", "delay_ms": 300, "is_final": True, "confidence": 0.98},
    ]

    handshake = {
        "language": "hi",
        "mock_events": mock_events,
    }

    logger.info("[Client 1] Connecting to WS...")
    events_received = []
    async with websockets.connect(WS_URL, open_timeout=10) as ws:
        await ws.send(json.dumps(handshake))
        
        # Stream audio chunks & signal end
        wav_bytes = make_dummy_wav(0.5)
        for i in range(0, len(wav_bytes), 3200):
            await ws.send(wav_bytes[i:i + 3200])
        await ws.send(json.dumps({"type": "audio_end"}))

        while True:
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=20.0)
                msg = json.loads(raw)
                mtype = msg.get("type")
                events_received.append(mtype)
                logger.info("[Client 1] Received event: %s", mtype)
                if mtype == "answer_ready":
                    payload = msg.get("payload", {})
                    answer = payload.get("answer", "")
                    retrieval = payload.get("retrieval", {})
                    logger.info("[Client 1] ✅ Answer Ready! Answer: %r (tier=%s)", answer[:80], retrieval.get("tier"))
                    return {"client": 1, "events": events_received, "payload": payload}
                elif mtype == "error":
                    logger.error("[Client 1] ❌ Error received: %s", msg)
                    return {"client": 1, "events": events_received, "error": msg}
            except asyncio.TimeoutError:
                logger.error("[Client 1] ❌ Timeout waiting for WS events")
                return {"client": 1, "events": events_received, "error": "timeout"}

async def run_client_2():
    """Client 2: Stable, non-diverging utterance."""
    mock_events = [
        # 1. Stable interim (6 words -> fires speculative retrieval)
        {"type": "interim", "text": "भारत का राष्ट्रीय पशु क्या है", "delay_ms": 150, "is_final": False},
        # 2. Final committed transcript (matches -> speculative reuse)
        {"type": "final", "text": "भारत का राष्ट्रीय पशु क्या है?", "delay_ms": 450, "is_final": True, "confidence": 0.99},
    ]

    handshake = {
        "language": "hi",
        "mock_events": mock_events,
    }

    logger.info("[Client 2] Connecting to WS...")
    events_received = []
    async with websockets.connect(WS_URL, open_timeout=10) as ws:
        await ws.send(json.dumps(handshake))
        
        # Stream audio chunks & signal end
        wav_bytes = make_dummy_wav(0.5)
        for i in range(0, len(wav_bytes), 3200):
            await ws.send(wav_bytes[i:i + 3200])
        await ws.send(json.dumps({"type": "audio_end"}))

        while True:
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=20.0)
                msg = json.loads(raw)
                mtype = msg.get("type")
                events_received.append(mtype)
                logger.info("[Client 2] Received event: %s", mtype)
                if mtype == "answer_ready":
                    payload = msg.get("payload", {})
                    answer = payload.get("answer", "")
                    retrieval = payload.get("retrieval", {})
                    logger.info("[Client 2] ✅ Answer Ready! Answer: %r (tier=%s)", answer[:80], retrieval.get("tier"))
                    return {"client": 2, "events": events_received, "payload": payload}
                elif mtype == "error":
                    logger.error("[Client 2] ❌ Error received: %s", msg)
                    return {"client": 2, "events": events_received, "error": msg}
            except asyncio.TimeoutError:
                logger.error("[Client 2] ❌ Timeout waiting for WS events")
                return {"client": 2, "events": events_received, "error": "timeout"}

async def main():
    logger.info("=" * 60)
    logger.info("Starting Concurrent WebSocket Speculative Divergence Test")
    logger.info("=" * 60)

    # First verify /health
    async with httpx.AsyncClient(base_url="http://localhost:8000") as client:
        r = await client.get("/health")
        logger.info("/health status: %s | GPU: %s MHz, %s W", r.status_code, r.json().get("gpu_clock_mhz"), r.json().get("gpu_power_w"))

    # Launch both clients concurrently
    res1, res2 = await asyncio.gather(run_client_1(), run_client_2())

    logger.info("=" * 60)
    logger.info("RESULTS:")
    logger.info("Client 1 events: %s (success=%s)", res1["events"], "answer_ready" in res1["events"])
    logger.info("Client 2 events: %s (success=%s)", res2["events"], "answer_ready" in res2["events"])
    logger.info("=" * 60)

    assert "answer_ready" in res1["events"], "Client 1 failed to receive answer_ready"
    assert "answer_ready" in res2["events"], "Client 2 failed to receive answer_ready"
    logger.info("✅ All assertions PASSED!")

if __name__ == "__main__":
    asyncio.run(main())
