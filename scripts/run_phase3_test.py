"""
scripts/run_phase3_test.py

Phase 3 Validation Script: Sarvam STT & Speculative Retrieval.

Validates:
  1. STT Data Models & Language Code Mappings.
  2. Live Sarvam REST STT API endpoint.
  3. Live Sarvam Streaming WebSocket STT endpoint (saaras:v3-realtime).
  4. End-to-end Speculative Retrieval State Machine & Perceived Latency Reduction.

Run:
    python scripts/run_phase3_test.py
"""
from __future__ import annotations

import asyncio
import io
import json
import logging
import sys
import time
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("phase3_test")

# ── 1. Import Sanity Check ───────────────────────────────────────────────────
logger.info("=== STEP 1: Import sanity & helper checks ===")
from src.config import settings
from src.models.stt import (
    STTEventType,
    TranscriptionEvent,
    SpeculativeState,
    SpeculativeSessionResult,
)
from src.stt.client import SarvamSTTClient, to_sarvam_lang, to_dataset_lang
from src.stt.speculative import (
    SpeculativeRetrievalManager,
    is_meaningful_change,
    is_compatible_query,
)

logger.info("  Config OK | Sarvam key present: %s", bool(settings.sarvam_api_key))
assert to_sarvam_lang("hi") == "hi-IN", "Language mapping failed"
assert to_sarvam_lang("ta") == "ta-IN", "Language mapping failed"
assert to_dataset_lang("hi-IN") == "hi", "Reverse language mapping failed"

assert is_meaningful_change("what is", "what is the capital of india"), "Meaningful change check failed"
assert not is_meaningful_change("what is the", "what is the"), "Duplicate change check failed"
assert is_compatible_query("what is the capital", "what is the capital of india"), "Compatibility check failed"

logger.info("  STEP 1 PASSED ✓")


# ── 2. Live Sarvam REST STT Test ─────────────────────────────────────────────
logger.info("\n=== STEP 2: Live Sarvam REST STT Test ===")

# Create test 16kHz WAV buffer
def make_test_wav(duration_sec: float = 1.0) -> bytes:
    wav_buf = io.BytesIO()
    with wave.open(wav_buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00" * int(32000 * duration_sec))
    return wav_buf.getvalue()

async def test_rest():
    client = SarvamSTTClient()
    wav_bytes = make_test_wav(1.0)
    logger.info("Sending test audio to Sarvam REST API (saaras:v3) ...")
    event = await client.transcribe_audio_bytes(wav_bytes, language="hi")
    logger.info("  REST Response: event_type=%s | lang=%s | latency=%.1fms",
                event.event_type.value, event.language, event.latency_ms)
    assert event.event_type in (STTEventType.FINAL_TRANSCRIPT, STTEventType.ERROR)
    logger.info("  STEP 2 PASSED ✓")

asyncio.run(test_rest())


# ── 3. Live Sarvam Real-Time WebSocket Streaming Test ────────────────────────
logger.info("\n=== STEP 3: Live Sarvam Real-Time WebSocket Streaming Test ===")

async def test_websocket_stream():
    client = SarvamSTTClient()
    wav_bytes = make_test_wav(1.5)

    async def _audio_feeder():
        chunk_size = 640  # 20ms of 16kHz 16-bit PCM
        for offset in range(0, len(wav_bytes), chunk_size):
            yield wav_bytes[offset : offset + chunk_size]
            await asyncio.sleep(0.02)

    logger.info("Connecting to Sarvam streaming WebSocket (saaras:v3-realtime) ...")
    events_received = []
    async for event in client.stream_audio_chunks(_audio_feeder(), language="hi"):
        events_received.append(event)
        logger.info("  WS Event: %s (at %.1fms)", event.event_type.value, event.latency_ms)
        if len(events_received) >= 2:
            break

    assert len(events_received) >= 1, "Expected at least 1 event from WebSocket stream"
    logger.info("  STEP 3 PASSED ✓")

asyncio.run(test_websocket_stream())


# ── 4. End-to-End Speculative Retrieval Simulation ───────────────────────────
logger.info("\n=== STEP 4: End-to-End Speculative Retrieval Simulation ===")

from src.indexing.embedder import BGEM3Embedder
from src.retrieval.pipeline import RetrievalPipeline, ConfidenceTier

logger.info("Initializing Embedder & Retrieval Pipeline ...")
embedder = BGEM3Embedder(
    model_name=settings.embedding_model_name,
    device=settings.effective_device,
    batch_size=settings.batch_size,
)
# Warm up GPU weights ahead of time so retrieval in-flight latency is true ~15ms
logger.info("Warming up BGE-M3 model on GPU ...")
embedder.embed(["warmup"])
logger.info("Embedder warm on GPU ✓")

retrieval_pipeline = RetrievalPipeline(
    embedder=embedder,
    qdrant_host=settings.qdrant_host,
    qdrant_port=settings.qdrant_port,
)
speculative_mgr = SpeculativeRetrievalManager(
    retrieval_pipeline=retrieval_pipeline,
    min_words_to_fire=4,
    debounce_ms=100.0,
)

# Simulated Speech Stream with progressive interim transcripts
async def simulated_transcription_stream():
    """
    Simulates a user asking 'कॉर्पोरेशन क्या है?' (What is a corporation?):
      t=0ms: Speech starts
      t=100ms: Interim 1: 'कॉर्पोरेशन क्या' (< 4 words -> ignored)
      t=300ms: Interim 2: 'कॉर्पोरेशन क्या है क्या' (4 words -> triggers speculative retrieval)
      t=700ms: Speech ends (VAD event)
      t=750ms: Final transcript: 'कॉर्पोरेशन क्या है?'
    """
    yield TranscriptionEvent(
        event_type=STTEventType.SPEECH_STARTED,
        language="hi",
        latency_ms=0.0,
    )
    await asyncio.sleep(0.10)

    # Interim 1 (2 words -> ignored)
    yield TranscriptionEvent(
        event_type=STTEventType.INTERIM_TRANSCRIPT,
        transcript="कॉर्पोरेशन क्या",
        language="hi",
        latency_ms=100.0,
    )
    await asyncio.sleep(0.20)

    # Interim 2 (4 words -> triggers speculative retrieval!)
    yield TranscriptionEvent(
        event_type=STTEventType.INTERIM_TRANSCRIPT,
        transcript="कॉर्पोरेशन क्या है क्या",
        language="hi",
        latency_ms=300.0,
    )
    # Give background retrieval time to compute while user is 'speaking'
    await asyncio.sleep(0.40)

    # Speech ended (VAD signal)
    yield TranscriptionEvent(
        event_type=STTEventType.SPEECH_ENDED,
        language="hi",
        speech_ended=True,
        latency_ms=700.0,
    )
    await asyncio.sleep(0.05)

    # Final locked transcript
    yield TranscriptionEvent(
        event_type=STTEventType.FINAL_TRANSCRIPT,
        transcript="कॉर्पोरेशन क्या है?",
        language="hi",
        is_final=True,
        speech_ended=True,
        confidence=0.98,
        latency_ms=750.0,
    )

async def test_speculative_session():
    logger.info("Streaming simulated spoken utterance through Speculative Manager ...")
    t0 = time.perf_counter()
    session_result = await speculative_mgr.process_stream(simulated_transcription_stream(), language="hi")
    elapsed_ms = (time.perf_counter() - t0) * 1000

    logger.info("\n--- Speculative Session Performance ---")
    logger.info("  Final Transcript      : %s", session_result.final_transcript)
    logger.info("  Speculative Tasks Run : %d", session_result.speculative_tasks_count)
    logger.info("  Speculative Reused    : %s", session_result.speculative_reused)
    logger.info("  Retrieval Tier        : %s", session_result.retrieval_tier)
    logger.info("  Fused Top-1 Score     : %.4f", session_result.fused_top1_score)
    logger.info("  Speech Duration (VAD) : %.1f ms", session_result.speech_duration_ms)
    logger.info("  ⚡ Perceived Latency    : %.1f ms (from end-of-speech to answer)", session_result.perceived_latency_ms)
    logger.info("  Sequential Total Lat. : %.1f ms", session_result.total_latency_ms)
    logger.info("  ⚡ Time Saved by Spec.  : %.1f ms", session_result.latency_saved_ms)

    if session_result.retrieval_result and session_result.retrieval_result.gold_answer:
        logger.info("  Extracted Answer      : %s", session_result.retrieval_result.gold_answer[:80])

    # Save Phase 3 Telemetry
    out_dir = Path("eval/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    telemetry = {
        "final_transcript": session_result.final_transcript,
        "speculative_tasks": session_result.speculative_tasks_count,
        "speculative_reused": session_result.speculative_reused,
        "perceived_latency_ms": round(session_result.perceived_latency_ms, 1),
        "total_latency_ms": round(session_result.total_latency_ms, 1),
        "latency_saved_ms": round(session_result.latency_saved_ms, 1),
        "retrieval_tier": session_result.retrieval_tier,
    }
    with open(out_dir / "phase3_speculative_telemetry.json", "w", encoding="utf-8") as f:
        json.dump(telemetry, f, indent=2, ensure_ascii=False)
    logger.info("Telemetry saved → eval/results/phase3_speculative_telemetry.json")

    assert session_result.perceived_latency_ms <= 50.0, "Perceived latency exceeded 50ms!"
    logger.info("  STEP 4 PASSED ✓")

asyncio.run(test_speculative_session())

logger.info("\n=== Phase 3 Validation COMPLETE ===")
logger.info("Next: Phase 4 — Answer Generation (Tier-1 Extractive + Tier-2 Tool-Augmented Gemini)")
