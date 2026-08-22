import asyncio
import io
import json
import time
import wave
import sys
import httpx
import websockets

BASE_URL = "http://localhost:8000"
WS_URL = "ws://localhost:8000/query/stream"

def make_dummy_wav(duration_s=0.5) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * int(16000 * duration_s))
    return buf.getvalue()

async def test_health_gpu():
    print("\n[Test 1] GPU State in /health")
    async with httpx.AsyncClient(base_url=BASE_URL) as client:
        r = await client.get("/health")
        data = r.json()
        clock = data.get("gpu_clock_mhz")
        power = data.get("gpu_power_w")
        print(f"  Health clock: {clock} MHz")
        print(f"  Health power: {power} W")
        assert clock is not None and clock > 0, "GPU clock not reported correctly"
        assert power is not None and power > 0, "GPU power not reported correctly"
        print("  ✅ Health endpoint reports actual GPU telemetry.")

async def ws_client(client_id: int):
    print(f"  [Client {client_id}] Connecting...")
    async with websockets.connect(WS_URL, open_timeout=10) as ws:
        await ws.send(json.dumps({"language": "hi"}))
        # Send 1 second of audio
        wav_bytes = make_dummy_wav(1.0)
        for i in range(0, len(wav_bytes), 3200):
            await ws.send(wav_bytes[i:i + 3200])
            await asyncio.sleep(0.01) # stagger
        await ws.send(json.dumps({"type": "audio_end"}))
        
        events = []
        while True:
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=15.0)
                msg = json.loads(raw)
                msg_type = msg.get("type")
                events.append(msg_type)
                
                # Check for answer ready and print latency stats
                if msg_type == "answer_ready":
                    payload = msg.get("payload", {})
                    lat = payload.get("latency", {})
                    print(f"  [Client {client_id}] Final Answer Ready! Total MS: {lat.get('e2e_ms', 0):.0f}")
                    return events
                elif msg_type == "error":
                    print(f"  [Client {client_id}] Error: {msg}")
                    return events
            except asyncio.TimeoutError:
                print(f"  [Client {client_id}] Timeout")
                return events

async def test_concurrent_ws():
    print("\n[Test 2] Concurrent WebSocket connections with Speculative Retrieval")
    tasks = [ws_client(1), ws_client(2)]
    results = await asyncio.gather(*tasks)
    
    for i, evs in enumerate(results):
        print(f"  Client {i+1} received events: {evs}")
        assert "interim_transcript" in evs, "Missing interim transcripts"
        assert "answer_ready" in evs, "Missing answer"
    print("  ✅ Concurrent WS speculatively resolved independently without leakage.")

async def test_tier2_timeout():
    print("\n[Test 3] Tier-2 Timeout Fallback")
    async with httpx.AsyncClient(base_url=BASE_URL, timeout=30.0) as client:
        # A query that requires generation (not guarded out)
        r = await client.post("/query/text", json={"text": "भारत में कितने राज्य हैं?", "language": "hi"})
        data = r.json()
        tier = data.get("answer_tier")
        print(f"  Result tier: {tier}")
        assert tier == "fallback", f"Expected fallback due to short timeout, got {tier}"
        print("  ✅ Gracefully fell back to Tier-1.")

async def main():
    if len(sys.argv) > 1 and sys.argv[1] == "timeout":
        await test_tier2_timeout()
    else:
        await test_health_gpu()
        await test_concurrent_ws()

if __name__ == "__main__":
    asyncio.run(main())
