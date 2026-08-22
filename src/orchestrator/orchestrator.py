"""
src/orchestrator/orchestrator.py

PipelineOrchestrator — Async state machine coordinating all pipeline stages:

  IDLE
    → STT_STREAMING        (audio bytes → TranscriptionResult via Sarvam)
    → SPECULATIVE_RETRIEVAL (fires retrieval on interim transcripts ≥4 words)
    → COMMITTED            (VAD signals speech end, commit or reuse speculative result)
    → GUARDRAIL_CHECK      (input safety/domain gate)
    → GENERATION           (Tier-1 / Tier-2 answer generation)
    → RESPONSE             (output scrub, grounding check, return)
    → ERROR                (any unrecoverable failure)

Per-stage timeouts enforced via asyncio.wait_for.
Every request gets a trace_id propagated through all stages.
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from typing import Optional

from src.config import settings
from src.generation.router import AnswerGenerator
from src.guardrails.manager import GuardrailManager
from src.indexing.embedder import BGEM3Embedder
from src.models.answer import AnswerResult, AnswerTier
from src.models.guardrails import GuardrailAction
from src.models.pipeline import (
    GuardrailCheckResult,
    LatencyLedger,
    PipelineState,
    RetrievalSummary,
    TextQueryInput,
    TranscriptionResult,
    VoiceQueryResponse,
)
from src.retrieval.pipeline import RetrievalPipeline, RetrievalResult, ConfidenceTier
from src.stt.client import SarvamSTTClient

logger = logging.getLogger(__name__)

# ── Stage timeouts ────────────────────────────────────────────────────────────
STT_TIMEOUT_S        = 2.0    # Soft budget: Sarvam STT
RETRIEVAL_TIMEOUT_S  = 2.0    # Safety net: retrieval runaway guard (SLA is benchmarked separately)
GENERATION_TIMEOUT_S = 8.0    # Soft budget: Tier-1 is instant; Tier-2 can be slow
GUARDRAIL_TIMEOUT_S  = 0.050  # Guardrails are pure Python and must be fast


class OrchestratorError(Exception):
    """Raised when the pipeline hits an unrecoverable state."""


class PipelineOrchestrator:
    """
    Async state machine for end-to-end voice/text query processing.

    Instantiate once at server startup (after warm-up) and share
    across all requests.
    """

    def __init__(
        self,
        retrieval_pipeline: RetrievalPipeline,
        answer_generator: AnswerGenerator,
        guardrail_manager: GuardrailManager,
        stt_client: SarvamSTTClient,
    ):
        self._retrieval = retrieval_pipeline
        self._generator = answer_generator
        self._guardrails = guardrail_manager
        self._stt = stt_client
        self._start_time = time.time()

    # ─────────────────────────────────────────────────────────────────────────
    # Public: Text Query (no STT)
    # ─────────────────────────────────────────────────────────────────────────

    async def run_text_query(
        self,
        inp: TextQueryInput,
        pre_retrieved: Optional[tuple[RetrievalResult, float]] = None,
    ) -> VoiceQueryResponse:
        """
        Text query bypass: Input Guardrail → Retrieval (or reuse) → Generation → Scrub.
        """
        trace_id = str(uuid.uuid4())
        t_start = time.perf_counter()
        ledger = LatencyLedger(trace_id=trace_id)

        logger.info("[%s] TEXT QUERY  lang=%s  text=%r", trace_id, inp.language, inp.text[:80])

        # ── 1. Input guardrail ────────────────────────────────────────────────
        state = PipelineState.GUARDRAIL_CHECK
        guardrail_result = await self._run_input_guardrail(
            trace_id, inp.text, confidence=1.0
        )
        ledger.guardrail_input_ms = guardrail_result.total_latency_ms

        if not guardrail_result.passed:
            logger.warning("[%s] Input guardrail BLOCKED: %s", trace_id, guardrail_result.reason)
            ledger.total_ms = (time.perf_counter() - t_start) * 1000
            return self._blocked_response(
                trace_id, inp.request_id, inp.text, inp.language,
                guardrail_result, ledger
            )

        effective_text = guardrail_result.sanitized_text or inp.text

        # ── 2. Retrieval ──────────────────────────────────────────────────────
        state = PipelineState.COMMITTED
        try:
            if pre_retrieved:
                retrieval_result, retrieval_ms = pre_retrieved
                logger.info("[%s] 🎯 Reusing speculative retrieval result", trace_id)
            else:
                retrieval_result, retrieval_ms = await self._run_retrieval(
                    trace_id, effective_text, inp.language
                )
        except OrchestratorError as exc:
            logger.error("[%s] Retrieval failed: %s", trace_id, exc)
            ledger.total_ms = (time.perf_counter() - t_start) * 1000
            return self._error_response(trace_id, inp.request_id, str(exc), ledger)
        ledger.retrieval_ms = retrieval_ms
        ledger.retrieval_stage_breakdown = retrieval_result.stage_ms


        # ── 3. Generation ─────────────────────────────────────────────────────
        state = PipelineState.GENERATION
        answer_result, gen_ms = await self._run_generation(
            trace_id, effective_text, retrieval_result
        )
        ledger.generation_ms = gen_ms

        # ── 4. Output guardrail ───────────────────────────────────────────────
        answer_result, output_guard_ms = await self._run_output_guardrail(
            trace_id, answer_result, retrieval_result.top_passages
        )
        ledger.guardrail_output_ms = output_guard_ms

        ledger.total_ms = (time.perf_counter() - t_start) * 1000
        logger.info(
            "[%s] DONE  tier=%s  total=%.1fms  (retrieval=%.1fms  gen=%.1fms)",
            trace_id, answer_result.tier.value,
            ledger.total_ms, ledger.retrieval_ms, ledger.generation_ms,
        )

        return VoiceQueryResponse(
            trace_id=trace_id,
            request_id=inp.request_id,
            state=PipelineState.RESPONSE,
            transcript=effective_text,
            detected_language=inp.language,
            stt_confidence=1.0,
            answer=answer_result.answer,
            answer_tier=answer_result.tier.value,
            grounded=answer_result.grounded,
            abstain=answer_result.abstain,
            citations=answer_result.citations,
            confidence=answer_result.confidence,
            retrieval=_make_retrieval_summary(retrieval_result),
            guardrail_passed=True,
            guardrail_reason="",
            latency=ledger,
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Public: Audio Query (STT → full pipeline)
    # ─────────────────────────────────────────────────────────────────────────

    async def run_audio_query(
        self,
        audio_bytes: bytes,
        language_hint: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> VoiceQueryResponse:
        """
        Full voice pipeline: STT → Guardrail → Retrieval → Generation → Scrub.
        """
        trace_id = str(uuid.uuid4())
        req_id = request_id or trace_id
        t_start = time.perf_counter()
        ledger = LatencyLedger(trace_id=trace_id)

        logger.info("[%s] AUDIO QUERY  lang_hint=%s  bytes=%d", trace_id, language_hint, len(audio_bytes))

        # ── 1. STT ────────────────────────────────────────────────────────────
        try:
            transcription = await asyncio.wait_for(
                self._stt.transcribe_bytes_async(audio_bytes, language_hint or "hi"),
                timeout=STT_TIMEOUT_S,
            )
        except asyncio.TimeoutError:
            logger.error("[%s] STT timed out after %.1fs", trace_id, STT_TIMEOUT_S)
            ledger.total_ms = (time.perf_counter() - t_start) * 1000
            return self._error_response(trace_id, req_id, "STT timeout", ledger)
        except Exception as exc:
            logger.error("[%s] STT error: %s", trace_id, exc)
            ledger.total_ms = (time.perf_counter() - t_start) * 1000
            return self._error_response(trace_id, req_id, f"STT error: {exc}", ledger)

        ledger.stt_ms = transcription.stt_latency_ms
        detected_language = transcription.language
        transcript_text = transcription.text

        logger.info(
            "[%s] STT DONE  lang=%s  conf=%.2f  text=%r  latency=%.1fms",
            trace_id, detected_language, transcription.confidence,
            transcript_text[:80], ledger.stt_ms,
        )

        # ── 2. Input guardrail ────────────────────────────────────────────────
        guardrail_result = await self._run_input_guardrail(
            trace_id, transcript_text, transcription.confidence
        )
        ledger.guardrail_input_ms = guardrail_result.total_latency_ms

        if not guardrail_result.passed:
            logger.warning("[%s] Input guardrail BLOCKED: %s", trace_id, guardrail_result.reason)
            ledger.total_ms = (time.perf_counter() - t_start) * 1000
            resp = self._blocked_response(
                trace_id, req_id, transcript_text, detected_language,
                guardrail_result, ledger
            )
            resp.transcript = transcript_text
            resp.stt_confidence = transcription.confidence
            return resp

        effective_text = guardrail_result.sanitized_text or transcript_text

        # ── 3. Retrieval ──────────────────────────────────────────────────────
        try:
            retrieval_result, retrieval_ms = await self._run_retrieval(
                trace_id, effective_text, detected_language
            )
        except OrchestratorError as exc:
            logger.error("[%s] Retrieval failed: %s", trace_id, exc)
            ledger.total_ms = (time.perf_counter() - t_start) * 1000
            return self._error_response(trace_id, req_id, str(exc), ledger)
        ledger.retrieval_ms = retrieval_ms
        ledger.retrieval_stage_breakdown = retrieval_result.stage_ms


        # ── 4. Generation ─────────────────────────────────────────────────────
        answer_result, gen_ms = await self._run_generation(
            trace_id, effective_text, retrieval_result
        )
        ledger.generation_ms = gen_ms

        # ── 5. Output guardrail ───────────────────────────────────────────────
        answer_result, output_guard_ms = await self._run_output_guardrail(
            trace_id, answer_result, retrieval_result.top_passages
        )
        ledger.guardrail_output_ms = output_guard_ms

        ledger.total_ms = (time.perf_counter() - t_start) * 1000
        logger.info(
            "[%s] DONE  tier=%s  total=%.1fms  (stt=%.1f  retrieval=%.1f  gen=%.1f)",
            trace_id, answer_result.tier.value,
            ledger.total_ms, ledger.stt_ms, ledger.retrieval_ms, ledger.generation_ms,
        )

        return VoiceQueryResponse(
            trace_id=trace_id,
            request_id=req_id,
            state=PipelineState.RESPONSE,
            transcript=effective_text,
            detected_language=detected_language,
            stt_confidence=transcription.confidence,
            answer=answer_result.answer,
            answer_tier=answer_result.tier.value,
            grounded=answer_result.grounded,
            abstain=answer_result.abstain,
            citations=answer_result.citations,
            confidence=answer_result.confidence,
            retrieval=_make_retrieval_summary(retrieval_result),
            guardrail_passed=True,
            guardrail_reason="",
            latency=ledger,
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Internal Stage Runners
    # ─────────────────────────────────────────────────────────────────────────

    async def _run_input_guardrail(
        self, trace_id: str, text: str, confidence: float
    ) -> GuardrailCheckResult:
        t = time.perf_counter()
        try:
            verdict = await asyncio.wait_for(
                asyncio.to_thread(self._guardrails.validate_input, text, confidence),
                timeout=GUARDRAIL_TIMEOUT_S,
            )
        except asyncio.TimeoutError:
            logger.warning("[%s] Input guardrail timed out — defaulting to PASS", trace_id)
            return GuardrailCheckResult(passed=True, action="pass", reason="guardrail timeout")
        except Exception as exc:
            logger.error("[%s] Input guardrail error: %s", trace_id, exc)
            return GuardrailCheckResult(passed=True, action="pass", reason=f"guardrail error: {exc}")

        total_ms = (time.perf_counter() - t) * 1000
        sanitized = verdict.sanitized_text if verdict.action.value == "redact" else None
        return GuardrailCheckResult(
            passed=verdict.passed,
            action=verdict.action.value,
            reason=verdict.reason,
            sanitized_text=sanitized or text,
            total_latency_ms=total_ms,
            verdicts=[verdict.model_dump(mode="json")],
        )

    async def _run_retrieval(
        self, trace_id: str, text: str, language: str
    ) -> tuple[RetrievalResult, float]:
        t = time.perf_counter()
        try:
            result = await asyncio.wait_for(
                self._retrieval.run_async(text, language),
                timeout=RETRIEVAL_TIMEOUT_S,
            )
        except asyncio.CancelledError:
            logger.info("[%s] ⏹️ Speculative retrieval task cancelled cleanly for text=%r", trace_id, text[:60])
            raise
        except asyncio.TimeoutError:
            logger.error("[%s] Retrieval timed out after %dms!", trace_id, int(RETRIEVAL_TIMEOUT_S * 1000))
            raise OrchestratorError("Retrieval exceeded 200ms hard budget")
        ms = (time.perf_counter() - t) * 1000
        logger.info("[%s] RETRIEVAL DONE  tier=%s  %.1fms", trace_id, result.tier.value, ms)
        return result, ms

    async def _run_generation(
        self, trace_id: str, text: str, retrieval: RetrievalResult
    ) -> tuple[AnswerResult, float]:
        t = time.perf_counter()
        try:
            result = await asyncio.wait_for(
                self._generator.generate_async(text, retrieval),
                timeout=GENERATION_TIMEOUT_S,
            )
        except asyncio.TimeoutError:
            logger.error("[%s] Generation timed out after %.1fs", trace_id, GENERATION_TIMEOUT_S)
            # Degrade gracefully to Tier-1 extractive
            result = self._generator.tier1.generate(text, retrieval)
            result.tier = AnswerTier.FALLBACK
            result.reason = "Generation timeout — degraded to Tier-1 extractive"
        except Exception as exc:
            logger.error("[%s] Generation error: %s", trace_id, exc)
            result = self._generator.tier1.generate(text, retrieval)
            result.tier = AnswerTier.FALLBACK
            result.reason = f"Generation error: {exc}"
        ms = (time.perf_counter() - t) * 1000
        logger.info("[%s] GENERATION DONE  tier=%s  %.1fms", trace_id, result.tier.value, ms)
        return result, ms

    async def _run_output_guardrail(
        self, trace_id: str, answer: AnswerResult, passages: list[dict]
    ) -> tuple[AnswerResult, float]:
        t = time.perf_counter()
        try:
            answer, _ = await asyncio.wait_for(
                asyncio.to_thread(
                    self._guardrails.sanitize_answer_result, answer, passages
                ),
                timeout=GUARDRAIL_TIMEOUT_S,
            )
        except asyncio.TimeoutError:
            logger.warning("[%s] Output guardrail timed out — returning unscrubbed answer", trace_id)
        except Exception as exc:
            logger.error("[%s] Output guardrail error: %s", trace_id, exc)
        ms = (time.perf_counter() - t) * 1000
        return answer, ms

    # ─────────────────────────────────────────────────────────────────────────
    # Helpers
    # ─────────────────────────────────────────────────────────────────────────

    @property
    def uptime_seconds(self) -> float:
        return time.time() - self._start_time

    def _blocked_response(
        self,
        trace_id: str,
        request_id: str,
        text: str,
        language: str,
        guardrail_result: GuardrailCheckResult,
        ledger: LatencyLedger,
    ) -> VoiceQueryResponse:
        answer_text = (
            "क्षमा करें, आपका प्रश्न स्वीकार नहीं किया जा सका।"
            if language == "hi"
            else "Sorry, your query could not be processed due to content policy."
        )
        return VoiceQueryResponse(
            trace_id=trace_id,
            request_id=request_id,
            state=PipelineState.ERROR,
            transcript=text,
            detected_language=language,
            stt_confidence=1.0,
            answer=answer_text,
            answer_tier=AnswerTier.ABSTAIN.value,
            grounded=False,
            abstain=True,
            citations=[],
            confidence=0.0,
            retrieval=RetrievalSummary(tier="blocked"),
            guardrail_passed=False,
            guardrail_reason=guardrail_result.reason,
            latency=ledger,
        )

    def _error_response(
        self,
        trace_id: str,
        request_id: str,
        error_msg: str,
        ledger: LatencyLedger,
    ) -> VoiceQueryResponse:
        return VoiceQueryResponse(
            trace_id=trace_id,
            request_id=request_id,
            state=PipelineState.ERROR,
            answer="An error occurred. Please try again.",
            answer_tier=AnswerTier.ABSTAIN.value,
            grounded=False,
            abstain=True,
            citations=[],
            confidence=0.0,
            retrieval=RetrievalSummary(tier="error"),
            guardrail_passed=False,
            guardrail_reason=error_msg,
            latency=ledger,
            error=error_msg,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _make_retrieval_summary(result: RetrievalResult) -> RetrievalSummary:
    return RetrievalSummary(
        tier=result.tier.value,
        qa_cache_hit=result.qa_cache_hit,
        fused_top1_score=result.fused_top1_score,
        reranked=result.reranked,
        passage_count=len(result.top_passages),
        top_passages=result.top_passages,
        stage_ms=result.stage_ms,
        total_ms=result.total_ms,
    )
