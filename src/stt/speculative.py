"""
src/stt/speculative.py

Speculative Retrieval Manager & Concurrent State Machine.
Fires retrieval passes concurrently while speech is still being transcribed.

Architecture:
  [User Speaking] ──► Interim #1 (2 words)   ──► Ignored (< 4 words)
                  ──► Interim #2 (5 words)   ──► FIRE Speculative Retrieval #1 (in-flight asyncio.Task)
                  ──► Interim #3 (7 words)   ──► Debounced (150ms) / Cancel old & Fire #2
                  ──► Speech Ended (VAD)     ──► Reconcile with Final Transcript:
                                                 - If matching: REUSE result instantly (~0ms perceived latency!)
                                                 - If in-flight: await completion
                                                 - If diverged: cancel & fire final pass
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import AsyncGenerator, Optional

from src.models.stt import (
    SpeculativeRetrievalRecord,
    SpeculativeSessionResult,
    SpeculativeState,
    STTEventType,
    TranscriptionEvent,
)
from src.retrieval.pipeline import RetrievalPipeline, RetrievalResult

logger = logging.getLogger(__name__)

# Speculative triggers and debounce settings
MIN_WORDS_TO_FIRE = 4         # Design rule: interim must have >= 4 words
DEBOUNCE_WINDOW_MS = 150.0    # 150ms debounce window between interim re-fires


def is_meaningful_change(prev_text: str, new_text: str) -> bool:
    """
    Checks if new interim transcript is meaningfully different from previous.
    Returns True if word count increased by >= 2 or completely changed.
    """
    if not prev_text:
        return True
    prev_words = prev_text.strip().split()
    new_words = new_text.strip().split()
    if len(new_words) < len(prev_words):
        return True  # ASR corrected / trimmed previous hypothesis
    return (len(new_words) - len(prev_words)) >= 2 or not new_text.startswith(prev_text[:len(prev_text)//2])


import string
_PUNCT = set(string.punctuation + "।॥؟،؛?¿!¡")


def is_compatible_query(speculative_query: str, final_query: str) -> bool:
    """
    Checks if a speculative query matches or closely aligns with the final query.
    Returns True if exact match, prefix match, or high word overlap after punctuation stripping.
    """
    s_clean = "".join(c for c in speculative_query if c not in _PUNCT).strip().lower()
    f_clean = "".join(c for c in final_query if c not in _PUNCT).strip().lower()
    if not s_clean or not f_clean:
        return False
    if s_clean == f_clean:
        return True
    if f_clean.startswith(s_clean) or s_clean.startswith(f_clean):
        return True
    # Word-level overlap (Jaccard similarity >= 0.60)
    s_words = set(s_clean.split())
    f_words = set(f_clean.split())
    if not s_words or not f_words:
        return False
    overlap = len(s_words & f_words) / len(s_words | f_words)
    return overlap >= 0.60


class SpeculativeRetrievalManager:
    """
    Coordinates streaming STT events with speculative retrieval execution.
    """

    def __init__(
        self,
        retrieval_pipeline: RetrievalPipeline,
        min_words_to_fire: int = MIN_WORDS_TO_FIRE,
        debounce_ms: float = DEBOUNCE_WINDOW_MS,
    ):
        self.pipeline = retrieval_pipeline
        self.min_words_to_fire = min_words_to_fire
        self.debounce_ms = debounce_ms

    async def process_stream(
        self,
        event_stream: AsyncGenerator[TranscriptionEvent, None],
        language: str = "hi",
    ) -> SpeculativeSessionResult:
        """
        Consumes an asynchronous stream of TranscriptionEvents, manages speculative
        retrieval tasks, and delivers the reconciled answer on speech end.
        """
        t_session_start = time.perf_counter()
        session_result = SpeculativeSessionResult(language=language)

        state = SpeculativeState.IDLE
        active_task: Optional[asyncio.Task[RetrievalResult]] = None
        active_record: Optional[SpeculativeRetrievalRecord] = None
        last_fired_query = ""
        last_fired_time_ms = 0.0
        records: list[SpeculativeRetrievalRecord] = []
        final_transcript = ""
        speech_ended_time: Optional[float] = None
        confidence = 1.0

        async for event in event_stream:
            t_now_ms = (time.perf_counter() - t_session_start) * 1000

            if event.event_type == STTEventType.INTERIM_TRANSCRIPT:
                interim_text = event.transcript.strip()
                words = interim_text.split()

                # Condition 1: Word count threshold
                if len(words) < self.min_words_to_fire:
                    logger.debug("Interim ignored (< %d words): '%s'", self.min_words_to_fire, interim_text)
                    continue

                # Condition 2: Debounce check
                time_since_last_fire = t_now_ms - last_fired_time_ms
                if time_since_last_fire < self.debounce_ms:
                    logger.debug("Interim debounced (< %.0fms): '%s'", self.debounce_ms, interim_text)
                    continue

                # Condition 3: Meaningful change check
                if not is_meaningful_change(last_fired_query, interim_text):
                    continue

                # Fire Speculative Retrieval Task
                logger.info("⚡ FIRING SPECULATIVE RETRIEVAL for: '%s' (at %.1fms)", interim_text, t_now_ms)
                
                # Cancel previous in-flight task if still running
                if active_task and not active_task.done():
                    active_task.cancel()
                    if active_record:
                        active_record.cancelled = True

                state = SpeculativeState.SPECULATIVE_RETRIEVAL
                record = SpeculativeRetrievalRecord(
                    partial_query=interim_text,
                    triggered_at_ms=t_now_ms,
                )
                records.append(record)
                active_record = record
                last_fired_query = interim_text
                last_fired_time_ms = t_now_ms

                # Launch async retrieval in background
                async def _speculative_worker(rec: SpeculativeRetrievalRecord, q: str):
                    try:
                        res = await self.pipeline.run_async(q, language)
                        rec.result = res
                        rec.completed_at_ms = (time.perf_counter() - t_session_start) * 1000
                        logger.info("✅ Speculative retrieval ready for '%s' (total_ms=%.1f)", q, res.total_ms)
                        return res
                    except asyncio.CancelledError:
                        rec.cancelled = True
                        raise
                    except Exception as e:
                        logger.warning("Speculative retrieval failed: %s", e)
                        return None

                active_task = asyncio.create_task(_speculative_worker(record, interim_text))

            elif event.event_type == STTEventType.SPEECH_ENDED:
                if speech_ended_time is None:
                    speech_ended_time = time.perf_counter()
                if event.transcript:
                    final_transcript = event.transcript.strip()

            elif event.event_type == STTEventType.FINAL_TRANSCRIPT:
                speech_ended_time = time.perf_counter()
                if event.transcript:
                    final_transcript = event.transcript.strip()
                if event.confidence:
                    confidence = event.confidence
                break

        if speech_ended_time is None:
            speech_ended_time = time.perf_counter()

        t_vad_ms = (speech_ended_time - t_session_start) * 1000
        session_result.speech_duration_ms = t_vad_ms
        session_result.final_transcript = final_transcript
        session_result.confidence = confidence
        session_result.speculative_tasks_count = len(records)

        # ── Reconcile Speculative Result with Final Transcript ────────────────
        final_retrieval_result: Optional[RetrievalResult] = None
        reused = False

        if active_record and is_compatible_query(active_record.partial_query, final_transcript):
            if active_task and not active_task.done():
                logger.info("⏳ Awaiting in-flight speculative task for '%s'...", active_record.partial_query)
                try:
                    final_retrieval_result = await active_task
                except Exception:
                    final_retrieval_result = None

            elif active_record.result is not None:
                logger.info("🎯 INSTANT SPECULATIVE REUSE! Query '%s' matched '%s'",
                            active_record.partial_query, final_transcript)
                final_retrieval_result = active_record.result
                active_record.reused = True
                reused = True

        # Fallback: if no compatible speculative result available, run final pass
        if final_retrieval_result is None and final_transcript:
            logger.info("🔄 Running final retrieval pass for: '%s'", final_transcript)
            final_retrieval_result = await self.pipeline.run_async(final_transcript, language)

        t_session_end = time.perf_counter()
        perceived_latency_ms = (t_session_end - speech_ended_time) * 1000
        total_session_ms = (t_session_end - t_session_start) * 1000

        # Theoretical sequential latency without speculative execution
        retrieval_cost_ms = final_retrieval_result.total_ms if final_retrieval_result else 50.0
        sequential_latency_ms = t_vad_ms + retrieval_cost_ms

        session_result.speculative_reused = reused
        session_result.perceived_latency_ms = max(0.0, perceived_latency_ms)
        session_result.total_latency_ms = total_session_ms
        session_result.latency_saved_ms = max(0.0, sequential_latency_ms - total_session_ms)
        session_result.retrieval_result = final_retrieval_result
        if final_retrieval_result:
            session_result.retrieval_tier = final_retrieval_result.tier.value
            session_result.fused_top1_score = final_retrieval_result.fused_top1_score

        logger.info(
            "🏁 SESSION COMPLETE | Final: '%s' | Reused: %s | Perceived Latency: %.1fms | Saved: %.1fms",
            final_transcript, reused, perceived_latency_ms, session_result.latency_saved_ms,
        )

        return session_result
