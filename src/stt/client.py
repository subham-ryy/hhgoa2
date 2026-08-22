"""
src/stt/client.py

Sarvam AI Speech-to-Text client.
Supports:
  1. Streaming WebSocket (saaras:v3-realtime) — async generator emitting TranscriptionEvents.
  2. Batch REST fallback (saaras:v3) — with exponential backoff (100ms -> 300ms).
  3. Automatic language mapping across 14 Indic languages + English.
"""
from __future__ import annotations

import asyncio
import io
import json
import logging
import time
import wave
from typing import AsyncGenerator, Optional

import httpx
import websockets

from src.config import settings
from src.models.stt import STTEventType, TranscriptionEvent, TranscriptionWord

logger = logging.getLogger(__name__)

SARVAM_REST_URL = "https://api.sarvam.ai/speech-to-text"
SARVAM_WS_URL = "wss://api.sarvam.ai/speech-to-text-realtime/ws"

# Language code mapping: 2-letter / ISO dataset code -> Sarvam language_code
LANGUAGE_MAP = {
    "hi": "hi-IN",
    "ta": "ta-IN",
    "te": "te-IN",
    "bn": "bn-IN",
    "gu": "gu-IN",
    "kn": "kn-IN",
    "ml": "ml-IN",
    "mr": "mr-IN",
    "or": "od-IN",
    "pa": "pa-IN",
    "ne": "ne-NP",
    "sa": "sa-IN",
    "ur": "ur-IN",
    "as": "as-IN",
    "en": "en-IN",
    "unknown": "unknown",
}


def to_sarvam_lang(lang: str) -> str:
    """Convert dataset language code (e.g. 'hi') to Sarvam language_code ('hi-IN')."""
    return LANGUAGE_MAP.get(lang.lower(), f"{lang}-IN")


def to_dataset_lang(sarvam_code: str) -> str:
    """Convert Sarvam language_code ('hi-IN') to dataset language code ('hi')."""
    for k, v in LANGUAGE_MAP.items():
        if v.lower() == sarvam_code.lower():
            return k
    return sarvam_code.split("-")[0].lower() if "-" in sarvam_code else sarvam_code.lower()


class SarvamSTTClient:
    """
    Client for Sarvam AI Speech-to-Text.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        default_language: str = "hi",
        rest_timeout_sec: float = 15.0,
        ws_connect_timeout_sec: float = 10.0,
    ):
        self.api_key = api_key or settings.sarvam_api_key
        if not self.api_key:
            logger.warning("No Sarvam API key provided! Check .env (SARVAM_API_KEY).")
        self.default_language = default_language
        self.rest_timeout_sec = rest_timeout_sec
        self.ws_connect_timeout_sec = ws_connect_timeout_sec

    # ─────────────────────────────────────────────────────────────────────────
    # 1. Batch REST STT (with exponential retry & fallback)
    # ─────────────────────────────────────────────────────────────────────────

    async def transcribe_audio_bytes(
        self,
        audio_bytes: bytes,
        language: Optional[str] = None,
        model: str = "saaras:v3",
        max_retries: int = 2,
    ) -> TranscriptionEvent:
        """
        Transcribes full audio bytes (WAV/PCM/MP3) via Sarvam REST API.
        Includes exponential backoff retry (100ms -> 300ms).
        """
        lang = language or self.default_language
        sarvam_lang = to_sarvam_lang(lang)
        headers = {"api-subscription-key": self.api_key}

        # Wrap in WAV container if raw PCM
        if not audio_bytes.startswith(b"RIFF"):
            wav_buf = io.BytesIO()
            with wave.open(wav_buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(audio_bytes)
            send_bytes = wav_buf.getvalue()
        else:
            send_bytes = audio_bytes

        t0 = time.perf_counter()
        last_error = None

        for attempt in range(1, max_retries + 1):
            try:
                files = {"file": ("audio.wav", send_bytes, "audio/wav")}
                data = {"model": model, "language_code": sarvam_lang}

                async with httpx.AsyncClient(timeout=self.rest_timeout_sec) as client:
                    resp = await client.post(SARVAM_REST_URL, headers=headers, files=files, data=data)

                if resp.status_code == 200:
                    res_json = resp.json()
                    transcript = res_json.get("transcript", "").strip()
                    detected_sarvam_lang = res_json.get("language_code", sarvam_lang)
                    detected_lang = to_dataset_lang(detected_sarvam_lang)
                    confidence = float(res_json.get("language_probability", 1.0))
                    latency_ms = (time.perf_counter() - t0) * 1000

                    return TranscriptionEvent(
                        event_type=STTEventType.FINAL_TRANSCRIPT,
                        transcript=transcript,
                        language=detected_lang,
                        language_code=detected_sarvam_lang,
                        confidence=confidence,
                        is_final=True,
                        speech_ended=True,
                        latency_ms=latency_ms,
                        raw_payload=res_json,
                    )
                else:
                    last_error = f"HTTP {resp.status_code}: {resp.text}"
                    logger.warning("Sarvam REST attempt %d failed: %s", attempt, last_error)

            except Exception as exc:
                last_error = str(exc)
                logger.warning("Sarvam REST attempt %d error: %s", attempt, exc)

            if attempt < max_retries:
                backoff_ms = 100 * (3 ** (attempt - 1))  # 100ms, 300ms
                await asyncio.sleep(backoff_ms / 1000.0)

        latency_ms = (time.perf_counter() - t0) * 1000
        logger.error("Sarvam REST failed after %d retries: %s", max_retries, last_error)
        return TranscriptionEvent(
            event_type=STTEventType.ERROR,
            transcript="",
            language=lang,
            confidence=0.0,
            is_final=True,
            speech_ended=True,
            latency_ms=latency_ms,
            raw_payload={"error": last_error},
        )

    # ─────────────────────────────────────────────────────────────────────────
    # 2. Streaming WebSocket STT (saaras:v3-realtime)
    # ─────────────────────────────────────────────────────────────────────────

    async def stream_audio_chunks(
        self,
        audio_stream: AsyncGenerator[bytes, None],
        language: Optional[str] = None,
        model: str = "saaras:v3-realtime",
    ) -> AsyncGenerator[TranscriptionEvent, None]:
        """
        Connects to Sarvam real-time WebSocket, streams audio frames concurrently,
        and yields incoming TranscriptionEvents (Interim, Speech Ended, Final).
        """
        lang = language or self.default_language
        sarvam_lang = to_sarvam_lang(lang)
        ws_url = (
            f"{SARVAM_WS_URL}?api-subscription-key={self.api_key}"
            f"&language_code={sarvam_lang}&model={model}&encoding=linear16&sample_rate=16000"
        )

        headers = {"api-subscription-key": self.api_key}
        t_start = time.perf_counter()

        try:
            async with websockets.connect(
                ws_url,
                additional_headers=headers,
                open_timeout=self.ws_connect_timeout_sec,
            ) as ws:
                logger.debug("Connected to Sarvam streaming WebSocket (lang=%s)", sarvam_lang)

                queue: asyncio.Queue[Optional[TranscriptionEvent]] = asyncio.Queue()
                stop_event = asyncio.Event()

                # Task A: Send audio chunks into WebSocket
                async def _sender():
                    try:
                        async for chunk in audio_stream:
                            if not chunk:
                                continue
                            await ws.send(chunk)
                        # All audio sent; wait a bit then close cleanly
                        await asyncio.sleep(0.5)
                    except Exception as e:
                        logger.warning("STT WebSocket sender error: %s", e)
                    finally:
                        stop_event.set()

                # Task B: Receive server events
                async def _receiver():
                    try:
                        while not stop_event.is_set():
                            try:
                                msg = await asyncio.wait_for(ws.recv(), timeout=1.0)
                            except asyncio.TimeoutError:
                                continue

                            t_now = (time.perf_counter() - t_start) * 1000
                            data = json.loads(msg) if isinstance(msg, str) else {}
                            event_name = data.get("event", "")

                            if event_name == "session.begin":
                                await queue.put(
                                    TranscriptionEvent(
                                        event_type=STTEventType.SESSION_BEGIN,
                                        language=lang,
                                        language_code=sarvam_lang,
                                        latency_ms=t_now,
                                        raw_payload=data,
                                    )
                                )
                            elif event_name == "speech.started":
                                await queue.put(
                                    TranscriptionEvent(
                                        event_type=STTEventType.SPEECH_STARTED,
                                        language=lang,
                                        language_code=sarvam_lang,
                                        latency_ms=t_now,
                                        raw_payload=data,
                                    )
                                )
                            elif event_name in ("transcript", "transcript.interim", "turn.interim"):
                                transcript = data.get("transcript", "").strip()
                                if transcript:
                                    await queue.put(
                                        TranscriptionEvent(
                                            event_type=STTEventType.INTERIM_TRANSCRIPT,
                                            transcript=transcript,
                                            language=lang,
                                            language_code=sarvam_lang,
                                            is_final=False,
                                            latency_ms=t_now,
                                            raw_payload=data,
                                        )
                                    )
                            elif event_name in ("turn.completed", "transcript.final", "turn.end"):
                                transcript = data.get("transcript", "").strip()
                                await queue.put(
                                    TranscriptionEvent(
                                        event_type=STTEventType.FINAL_TRANSCRIPT,
                                        transcript=transcript,
                                        language=lang,
                                        language_code=sarvam_lang,
                                        is_final=True,
                                        speech_ended=True,
                                        latency_ms=t_now,
                                        raw_payload=data,
                                    )
                                )
                                break
                            elif event_name == "speech.ended":
                                await queue.put(
                                    TranscriptionEvent(
                                        event_type=STTEventType.SPEECH_ENDED,
                                        speech_ended=True,
                                        latency_ms=t_now,
                                        raw_payload=data,
                                    )
                                )
                            elif event_name == "error":
                                err_msg = data.get("message", "Unknown error")
                                logger.error("Sarvam STT streaming error event: %s", err_msg)
                                await queue.put(
                                    TranscriptionEvent(
                                        event_type=STTEventType.ERROR,
                                        transcript="",
                                        is_final=True,
                                        latency_ms=t_now,
                                        raw_payload=data,
                                    )
                                )
                                break
                    except Exception as e:
                        logger.warning("STT WebSocket receiver note: %s", e)
                    finally:
                        await queue.put(None)  # Sentinel to end stream

                sender_task = asyncio.create_task(_sender())
                receiver_task = asyncio.create_task(_receiver())

                while True:
                    event = await queue.get()
                    if event is None:
                        break
                    yield event

                sender_task.cancel()
                receiver_task.cancel()

        except Exception as ws_err:
            logger.error("Sarvam WebSocket connection error: %s", ws_err)
            # Yield error event
            yield TranscriptionEvent(
                event_type=STTEventType.ERROR,
                transcript="",
                language=lang,
                is_final=True,
                speech_ended=True,
                latency_ms=(time.perf_counter() - t_start) * 1000,
                raw_payload={"error": str(ws_err)},
            )

    # ─────────────────────────────────────────────────────────────────────────
    # 3. Convenience wrapper used by PipelineOrchestrator
    # ─────────────────────────────────────────────────────────────────────────

    async def transcribe_bytes_async(
        self,
        audio_bytes: bytes,
        language: str = "hi",
    ) -> "TranscriptionResultSlim":
        """
        Thin wrapper around transcribe_audio_bytes that returns a simple
        dataclass consumed by PipelineOrchestrator (avoiding a circular import
        with src.models.pipeline).
        """
        event = await self.transcribe_audio_bytes(audio_bytes, language=language)
        return TranscriptionResultSlim(
            text=event.transcript or "",
            language=event.language or language,
            confidence=event.confidence,
            stt_latency_ms=event.latency_ms,
        )


class TranscriptionResultSlim:
    """Minimal result object returned by transcribe_bytes_async."""
    __slots__ = ("text", "language", "confidence", "stt_latency_ms")

    def __init__(self, text: str, language: str, confidence: float, stt_latency_ms: float):
        self.text = text
        self.language = language
        self.confidence = confidence
        self.stt_latency_ms = stt_latency_ms

