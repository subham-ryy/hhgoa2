"""
server.py

FastAPI server for the Voice-Enabled Multilingual RAG system.

Endpoints:
  POST /query/audio        — audio bytes → full pipeline → VoiceQueryResponse
  POST /query/text         — text query bypass → VoiceQueryResponse
  WebSocket /query/stream  — streaming audio in, streaming partial transcripts + final answer out
  GET  /health             — service status, model load, Qdrant collections, GPU state

Startup sequence:
  1. Load BGE-M3 embedder
  2. embedder.warm_up()  →  triggers CUDA kernel JIT + GPU clock boost
  3. Build RetrievalPipeline (gRPC transport)
  4. Run one dummy pipeline.run_async() call  →  warms gRPC connection pool
  5. Build AnswerGenerator + GuardrailManager + SarvamSTTClient
  6. Accept requests

This guarantees that the very first real user request hits a fully warm system.
"""
from __future__ import annotations

import asyncio
import json
import logging
import subprocess
import time
import uuid
from contextlib import asynccontextmanager
from typing import AsyncGenerator, Optional

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.config import settings
from src.generation.router import AnswerGenerator
from src.guardrails.manager import GuardrailManager
from src.indexing.embedder import BGEM3Embedder
from src.models.pipeline import (
    GuardrailCheckResult,
    HealthResponse,
    LatencyLedger,
    PipelineState,
    RetrievalSummary,
    ServiceStatus,
    TextQueryInput,
    VoiceQueryResponse,
    WSMessage,
    WSMessageType,
)
from src.orchestrator.orchestrator import PipelineOrchestrator
from src.retrieval.pipeline import RetrievalPipeline
from src.stt.client import SarvamSTTClient

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("server")

# ── Global Singletons (initialized in lifespan) ───────────────────────────────
_orchestrator: Optional[PipelineOrchestrator] = None
_embedder: Optional[BGEM3Embedder] = None
_server_start_time: float = time.time()
_last_request_time: float = time.time()
_heartbeat_task: Optional[asyncio.Task] = None


def _get_gpu_state() -> tuple[Optional[int], Optional[float]]:
    """Returns (sm_clock_mhz, power_w) from nvidia-smi, or (None, None)."""
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=clocks.current.sm,power.draw",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=2,
        )
        parts = [p.strip() for p in res.stdout.strip().split(",")]
        if len(parts) == 2:
            return int(parts[0]), float(parts[1])
    except Exception:
        pass
    return None, None


async def _gpu_keepalive_heartbeat():
    """
    Keeps the GPU SM clock in high-performance state (P0) during idle gaps.
    Fires a 1-token dummy forward pass (~1ms) every 4s ONLY if no query was processed.
    """
    logger.info("GPU keepalive heartbeat loop started (interval=4s)")
    while True:
        try:
            await asyncio.sleep(4.0)
            if (time.time() - _last_request_time) >= 4.0 and _embedder is not None:
                await asyncio.to_thread(_embedder.embed, ["ping"], True, True)
                logger.debug("GPU keepalive heartbeat fired (P0 sustained)")
        except asyncio.CancelledError:
            break
        except Exception as exc:
            logger.debug("GPU keepalive heartbeat exception: %s", exc)


# ── Lifespan: Startup + Shutdown ──────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global _orchestrator, _embedder, _server_start_time, _heartbeat_task, _last_request_time
    _server_start_time = time.time()
    _last_request_time = time.time()

    logger.info("=" * 60)
    logger.info("STARTUP: Voice RAG Server initializing...")
    logger.info("=" * 60)

    # Step 1: GPU state snapshot
    clock, power = _get_gpu_state()
    logger.info("[GPU BEFORE WARMUP] %s MHz, %s W", clock, power)

    # Step 2: Load embedder
    logger.info("Loading BGE-M3 embedder (device=%s)...", settings.effective_device)
    _embedder = BGEM3Embedder(
        model_name=settings.embedding_model_name,
        device=settings.effective_device,
        batch_size=settings.batch_size,
    )

    # Step 3: Warmup (CUDA kernels + GPU clock boost)
    logger.info("Running embedder warm-up...")
    warmup_ms = _embedder.warm_up()
    logger.info("Embedder warm-up complete: %.0fms", warmup_ms)

    # Step 4: Build retrieval pipeline (gRPC transport)
    logger.info("Building retrieval pipeline (gRPC transport)...")
    pipeline = RetrievalPipeline(
        embedder=_embedder,
        qdrant_host=settings.qdrant_host,
        qdrant_port=settings.qdrant_port,
        qdrant_grpc_port=settings.qdrant_grpc_port,
    )

    # Step 5: Warm up Qdrant gRPC connection pool
    logger.info("Warming up Qdrant gRPC connection pool...")
    t_conn = time.perf_counter()
    await pipeline.run_async("startup warmup query", "hi")
    conn_ms = (time.perf_counter() - t_conn) * 1000
    logger.info("Qdrant gRPC connection warm: %.0fms", conn_ms)

    # Step 6: Build remaining services
    logger.info("Building AnswerGenerator, GuardrailManager, SarvamSTTClient...")
    generator = AnswerGenerator(
        gemini_model="gemini-3.6-flash",
        gemini_api_key=settings.effective_google_api_key,
    )
    guardrails = GuardrailManager()
    stt_client = SarvamSTTClient(api_key=settings.sarvam_api_key)

    # Step 7: Wire orchestrator
    _orchestrator = PipelineOrchestrator(
        retrieval_pipeline=pipeline,
        answer_generator=generator,
        guardrail_manager=guardrails,
        stt_client=stt_client,
    )

    # Step 8: Start GPU keepalive heartbeat task
    _heartbeat_task = asyncio.create_task(_gpu_keepalive_heartbeat())

    clock, power = _get_gpu_state()
    logger.info("[GPU AFTER WARMUP] %s MHz, %s W", clock, power)
    logger.info("=" * 60)
    logger.info("STARTUP COMPLETE — server ready to accept requests.")
    logger.info("=" * 60)

    yield  # ── Server running ──────────────────────────────────────────────

    logger.info("SHUTDOWN: cleaning up...")
    if _heartbeat_task and not _heartbeat_task.done():
        _heartbeat_task.cancel()
    _orchestrator = None
    _embedder = None


# ── FastAPI App ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Voice-Enabled Multilingual RAG",
    description=(
        "End-to-end voice RAG pipeline for 14 Indic languages. "
        "Retrieval core < 200ms P99. Built on BGE-M3 + Qdrant + Sarvam STT + Gemini."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _require_orchestrator() -> PipelineOrchestrator:
    if _orchestrator is None:
        raise HTTPException(status_code=503, detail="Server is still initializing. Try again in a moment.")
    return _orchestrator


# ─────────────────────────────────────────────────────────────────────────────
# POST /query/audio
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/query/audio", response_model=VoiceQueryResponse, tags=["Query"])
async def query_audio(
    audio: UploadFile = File(..., description="WAV or raw PCM audio file (16kHz, 16-bit, mono)"),
    language: str = Form(default="hi", description="Language hint: hi, ta, te, bn, en, ..."),
):
    """
    Full voice pipeline:
    audio bytes → Sarvam STT → Input Guardrail → Retrieval → Generation → Output Scrub
    
    Returns structured VoiceQueryResponse with answer, citations, and full latency ledger.
    """
    global _last_request_time
    _last_request_time = time.time()
    orch = _require_orchestrator()
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Audio file is empty")

    request_id = str(uuid.uuid4())
    response = await orch.run_audio_query(
        audio_bytes=audio_bytes,
        language_hint=language,
        request_id=request_id,
    )
    return response


# ─────────────────────────────────────────────────────────────────────────────
# POST /query/text
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/query/text", response_model=VoiceQueryResponse, tags=["Query"])
async def query_text(inp: TextQueryInput):
    """
    Text query bypass (no STT):
    text → Input Guardrail → Retrieval → Generation → Output Scrub

    Use this for testing or text-only clients.
    """
    global _last_request_time
    _last_request_time = time.time()
    orch = _require_orchestrator()
    response = await orch.run_text_query(inp)
    return response


# ─────────────────────────────────────────────────────────────────────────────
# WebSocket /query/stream  (streaming audio in + streaming events out)
# ─────────────────────────────────────────────────────────────────────────────

@app.websocket("/query/stream")
async def query_stream(websocket: WebSocket):
    """
    WebSocket streaming endpoint.

    Client sends:
      1. A JSON handshake: {"language": "hi"}
      2. Binary audio frames (16kHz, 16-bit PCM) continuously
      3. A JSON marker to signal end of speech: {"type": "audio_end"}

    Server streams back JSON WSMessage events:
      - interim_transcript : {text: "..."} as Sarvam produces partials
      - final_transcript   : {text: "...", confidence: 0.95}
      - retrieval_started  : {}
      - answer_ready       : full VoiceQueryResponse payload
      - error              : {message: "..."}
    """
    orch = _require_orchestrator()
    trace_id = str(uuid.uuid4())
    global _last_request_time
    _last_request_time = time.time()
    await websocket.accept()
    logger.info("[%s] WebSocket connection opened", trace_id)

    try:
        # ── Handshake ──────────────────────────────────────────────────────────
        handshake_raw = await asyncio.wait_for(websocket.receive_text(), timeout=5.0)
        handshake = json.loads(handshake_raw)
        language = handshake.get("language", "hi")
        logger.info("[%s] WS handshake: lang=%s", trace_id, language)

        # ── Collect audio frames until end-of-speech marker ────────────────────
        audio_buffer = bytearray()
        while True:
            msg = await asyncio.wait_for(websocket.receive(), timeout=30.0)

            if "bytes" in msg:
                audio_buffer.extend(msg["bytes"])

            elif "text" in msg:
                data = json.loads(msg["text"])
                if data.get("type") == "audio_end":
                    break
                elif data.get("type") == "ping":
                    await websocket.send_text(
                        WSMessage(type=WSMessageType.PONG, trace_id=trace_id,
                                  timestamp_ms=time.perf_counter() * 1000).model_dump_json()
                    )

        if not audio_buffer:
            await websocket.send_text(WSMessage(
                type=WSMessageType.ERROR, trace_id=trace_id,
                payload={"message": "No audio received"},
                timestamp_ms=time.perf_counter() * 1000,
            ).model_dump_json())
            return

        # ── Notify client that STT is starting ────────────────────────────────
        await websocket.send_text(WSMessage(
            type=WSMessageType.RETRIEVAL_STARTED, trace_id=trace_id,
            payload={"stage": "stt_started", "audio_bytes": len(audio_buffer)},
            timestamp_ms=time.perf_counter() * 1000,
        ).model_dump_json())

        # ── Run STT + stream interim transcript (WITH SPECULATIVE RETRIEVAL) ──
        from src.stt.speculative import is_meaningful_change, is_compatible_query
        
        stt_client = orch._stt
        final_transcript = ""
        detected_language = language
        stt_confidence = 1.0
        t_stt_start = time.perf_counter()

        # Speculative State
        active_task: Optional[asyncio.Task] = None
        last_fired_query = ""
        last_fired_time_ms = 0.0
        debounce_ms = 150.0
        min_words = 4

        async def _audio_gen() -> AsyncGenerator[bytes, None]:
            chunk_size = 3200  # 100ms of 16kHz 16-bit mono
            buf = bytes(audio_buffer)
            for i in range(0, len(buf), chunk_size):
                yield buf[i:i + chunk_size]
                await asyncio.sleep(0)  # yield control

        import os
        from src.models.stt import TranscriptionEvent, STTEventType
        
        mock_events = handshake.get("mock_events")
        if mock_events:
            async def _custom_mock_stream() -> AsyncGenerator[TranscriptionEvent, None]:
                for ev in mock_events:
                    delay = ev.get("delay_ms", 100) / 1000.0
                    if delay > 0:
                        await asyncio.sleep(delay)
                    evt_type = STTEventType.FINAL_TRANSCRIPT if ev.get("is_final") else STTEventType.INTERIM_TRANSCRIPT
                    yield TranscriptionEvent(
                        event_type=evt_type,
                        transcript=ev.get("text", ""),
                        language=ev.get("language", language),
                        confidence=ev.get("confidence", 0.99),
                        is_final=ev.get("is_final", False),
                        latency_ms=time.perf_counter() * 1000,
                    )
            stt_event_stream = _custom_mock_stream()
        elif os.environ.get("MOCK_STT") == "1":
            async def _mock_stt_stream() -> AsyncGenerator[TranscriptionEvent, None]:
                yield TranscriptionEvent(event_type=STTEventType.INTERIM_TRANSCRIPT, transcript="भारत", language="hi", latency_ms=100)
                await asyncio.sleep(0.1)
                yield TranscriptionEvent(event_type=STTEventType.INTERIM_TRANSCRIPT, transcript="भारत की राजधानी", language="hi", latency_ms=200)
                await asyncio.sleep(0.2)
                yield TranscriptionEvent(event_type=STTEventType.INTERIM_TRANSCRIPT, transcript="भारत की राजधानी क्या", language="hi", latency_ms=400)
                await asyncio.sleep(0.3)
                yield TranscriptionEvent(event_type=STTEventType.INTERIM_TRANSCRIPT, transcript="भारत की राजधानी क्या है", language="hi", latency_ms=700)
                await asyncio.sleep(0.1)
                yield TranscriptionEvent(event_type=STTEventType.FINAL_TRANSCRIPT, transcript="भारत की राजधानी क्या है?", language="hi", confidence=0.99, is_final=True, latency_ms=800)
            stt_event_stream = _mock_stt_stream()
        else:
            stt_event_stream = stt_client.stream_audio_chunks(_audio_gen(), language=language)

        async for event in stt_event_stream:
            t_now_ms = time.perf_counter() * 1000

            if event.event_type.value == "transcript.interim" and event.transcript:
                interim_text = event.transcript.strip()
                await websocket.send_text(WSMessage(
                    type=WSMessageType.INTERIM_TRANSCRIPT,
                    trace_id=trace_id,
                    payload={"text": interim_text, "is_final": False},
                    timestamp_ms=t_now_ms,
                ).model_dump_json())

                # Speculative check
                words = interim_text.split()
                if len(words) >= min_words:
                    if (t_now_ms - last_fired_time_ms) >= debounce_ms:
                        if is_meaningful_change(last_fired_query, interim_text):
                            if active_task and not active_task.done():
                                logger.info("[%s] 🚫 CANCELLED superseded speculative retrieval for: '%s'", trace_id, last_fired_query)
                                active_task.cancel()

                            last_fired_query = interim_text
                            last_fired_time_ms = t_now_ms

                            logger.info("[%s] ⚡ FIRING SPECULATIVE RETRIEVAL: '%s'", trace_id, interim_text)
                            active_task = asyncio.create_task(
                                orch._run_retrieval(trace_id, interim_text, detected_language)
                            )

            elif event.event_type.value in ("transcript.final", "turn.completed"):
                final_transcript = event.transcript
                detected_language = event.language
                stt_confidence = event.confidence
                await websocket.send_text(WSMessage(
                    type=WSMessageType.FINAL_TRANSCRIPT,
                    trace_id=trace_id,
                    payload={"text": final_transcript, "confidence": stt_confidence, "is_final": True},
                    timestamp_ms=time.perf_counter() * 1000,
                ).model_dump_json())
                break

            elif event.event_type.value == "error":
                if active_task and not active_task.done():
                    active_task.cancel()
                await websocket.send_text(WSMessage(
                    type=WSMessageType.ERROR, trace_id=trace_id,
                    payload={"message": "STT error"},
                    timestamp_ms=time.perf_counter() * 1000,
                ).model_dump_json())
                return

        stt_ms = (time.perf_counter() - t_stt_start) * 1000

        if not final_transcript:
            # Fallback: use batch REST if streaming produced nothing
            if active_task and not active_task.done():
                active_task.cancel()
            slim = await stt_client.transcribe_bytes_async(bytes(audio_buffer), language)
            final_transcript = slim.text
            detected_language = slim.language
            stt_confidence = slim.confidence
            stt_ms = slim.stt_latency_ms

        if not final_transcript:
            await websocket.send_text(WSMessage(
                type=WSMessageType.ERROR, trace_id=trace_id,
                payload={"message": "Could not transcribe audio"},
                timestamp_ms=time.perf_counter() * 1000,
            ).model_dump_json())
            return

        # ── Notify retrieval starting ──────────────────────────────────────────
        await websocket.send_text(WSMessage(
            type=WSMessageType.RETRIEVAL_STARTED, trace_id=trace_id,
            payload={"stage": "retrieval", "query": final_transcript},
            timestamp_ms=time.perf_counter() * 1000,
        ).model_dump_json())

        # ── Reconcile Speculative Result ──────────────────────────────────────
        pre_retrieved = None
        if active_task and is_compatible_query(last_fired_query, final_transcript):
            logger.info("[%s] ⏳ Awaiting in-flight speculative retrieval...", trace_id)
            try:
                ret_result, ret_ms = await active_task
                pre_retrieved = (ret_result, ret_ms)
                logger.info("[%s] 🎯 INSTANT SPECULATIVE REUSE for '%s'!", trace_id, final_transcript)
            except asyncio.CancelledError:
                pass
            except Exception as e:
                logger.error("[%s] Speculative retrieval failed: %s", trace_id, e)
        else:
            if active_task and not active_task.done():
                active_task.cancel()

        # ── Run text pipeline (Guardrail → Retrieval → Generation) ────────────
        text_inp = TextQueryInput(
            text=final_transcript,
            language=detected_language,
            request_id=trace_id,
        )
        pipeline_result = await orch.run_text_query(text_inp, pre_retrieved=pre_retrieved)

        # Override STT latency into ledger
        pipeline_result.stt_confidence = stt_confidence
        pipeline_result.detected_language = detected_language
        pipeline_result.latency.stt_ms = stt_ms

        # ── Stream final answer ────────────────────────────────────────────────
        await websocket.send_text(WSMessage(
            type=WSMessageType.ANSWER_READY,
            trace_id=trace_id,
            payload=pipeline_result.model_dump(mode="json"),
            timestamp_ms=time.perf_counter() * 1000,
        ).model_dump_json())

    except asyncio.TimeoutError:
        logger.warning("[%s] WebSocket timeout", trace_id)
        try:
            await websocket.send_text(WSMessage(
                type=WSMessageType.ERROR, trace_id=trace_id,
                payload={"message": "Connection timed out"},
                timestamp_ms=time.perf_counter() * 1000,
            ).model_dump_json())
        except Exception:
            pass
    except WebSocketDisconnect:
        logger.info("[%s] WebSocket client disconnected", trace_id)
    except Exception as exc:
        logger.error("[%s] WebSocket error: %s", trace_id, exc, exc_info=True)
        try:
            await websocket.send_text(WSMessage(
                type=WSMessageType.ERROR, trace_id=trace_id,
                payload={"message": str(exc)},
                timestamp_ms=time.perf_counter() * 1000,
            ).model_dump_json())
        except Exception:
            pass
    finally:
        logger.info("[%s] WebSocket connection closed", trace_id)


# ─────────────────────────────────────────────────────────────────────────────
# GET /health
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health():
    """
    Health check — returns service status, Qdrant collection stats,
    model load state, and live GPU clock/power snapshot.
    """
    import torch
    gpu_available = torch.cuda.is_available()
    model_loaded = _embedder is not None and _embedder._model is not None

    # Qdrant check
    qdrant_connected = False
    collections: list[str] = []
    if _orchestrator is not None:
        try:
            result = await asyncio.wait_for(
                asyncio.to_thread(
                    _orchestrator._retrieval._qa_cache._client.get_collections
                ),
                timeout=1.0,
            )
            qdrant_connected = True
            collections = [c.name for c in result.collections]
        except Exception:
            qdrant_connected = False

    clock_mhz, power_w = _get_gpu_state()

    overall_status = ServiceStatus.OK
    if not model_loaded or not qdrant_connected:
        overall_status = ServiceStatus.DEGRADED
    if _orchestrator is None:
        overall_status = ServiceStatus.DOWN

    return HealthResponse(
        status=overall_status,
        qdrant_connected=qdrant_connected,
        model_loaded=model_loaded,
        gpu_available=gpu_available,
        gpu_clock_mhz=clock_mhz,
        gpu_power_w=power_w,
        qdrant_collections=collections,
        uptime_seconds=time.time() - _server_start_time,
        version="1.0.0",
    )


# ─────────────────────────────────────────────────────────────────────────────
# Static Files / Frontend Mount
# ─────────────────────────────────────────────────────────────────────────────
import os
from fastapi.staticfiles import StaticFiles

frontend_dist = os.path.join(os.path.dirname(__file__), "frontend", "dist")
if os.path.exists(frontend_dist):
    app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="frontend")
    logger.info("Mounted frontend static files from %s", frontend_dist)


# ─────────────────────────────────────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run(
        "server:app",
        host="0.0.0.0",
        port=8000,
        reload=False,           # Never reload in production — model warmup takes ~15s
        log_level="info",
        access_log=True,
    )
