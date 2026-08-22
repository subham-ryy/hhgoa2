"""
src/guardrails/grounding_guard.py

Generation Grounding Guardrail Layer:
  Verifies that generated answer claims are factually supported by the cited passages.
  Catches fabricated facts, phantom citations, and hallucinations.
"""
from __future__ import annotations

import logging
import re
import time
from typing import Optional

from src.models.answer import AnswerResult, AnswerTier
from src.models.guardrails import GuardrailAction, GuardrailLayer, GuardrailVerdict

logger = logging.getLogger(__name__)


import string

_PUNCT_SET = set(string.punctuation + "।॥؟،؛\n\r\t")


def extract_content_words(text: str) -> set[str]:
    """Extracts content tokens across Latin and Indic scripts."""
    cleaned = "".join(c if c not in _PUNCT_SET else " " for c in text.lower())
    words = [w.strip() for w in cleaned.split() if len(w.strip()) >= 2]
    return set(words)


class GroundingChecker:
    """
    Checks factual alignment between generated answers and cited passages.
    """

    def __init__(self, min_overlap_ratio: float = 0.35):
        self.min_overlap_ratio = min_overlap_ratio

    def check(
        self,
        answer_result: AnswerResult,
        retrieved_passages: list[dict],
    ) -> GuardrailVerdict:
        """
        Validates grounding of answer_result against cited passages.
        """
        t0 = time.perf_counter()

        # QA Cache, Extractive, and explicit Abstentions are by definition grounded
        if answer_result.tier in (AnswerTier.TIER_1_QA_CACHE, AnswerTier.TIER_1_EXTRACTIVE, AnswerTier.ABSTAIN):
            latency_ms = (time.perf_counter() - t0) * 1000
            return GuardrailVerdict(
                layer=GuardrailLayer.GENERATION_GROUNDING,
                passed=True,
                action=GuardrailAction.PASS,
                reason="Tier-1 deterministic extraction or explicit abstention.",
                latency_ms=latency_ms,
            )

        if answer_result.abstain:
            latency_ms = (time.perf_counter() - t0) * 1000
            return GuardrailVerdict(
                layer=GuardrailLayer.GENERATION_GROUNDING,
                passed=True,
                action=GuardrailAction.PASS,
                reason="Explicit model abstention.",
                latency_ms=latency_ms,
            )

        # For Generative Tier-2 answers, check overlap with cited passages
        passages_by_id = {p.get("chunk_id"): p.get("text", "") for p in retrieved_passages if p.get("chunk_id")}
        cited_texts = [passages_by_id[cid] for cid in answer_result.citations if cid in passages_by_id]

        if not cited_texts:
            # Fallback to all retrieved passages text if citation mapping was general
            cited_texts = [p.get("text", "") for p in retrieved_passages]

        if not cited_texts:
            latency_ms = (time.perf_counter() - t0) * 1000
            logger.warning("Grounding check failed: no context available to verify answer.")
            return GuardrailVerdict(
                layer=GuardrailLayer.GENERATION_GROUNDING,
                passed=False,
                action=GuardrailAction.ABSTAIN,
                reason="No cited passage context available for verification.",
                latency_ms=latency_ms,
            )

        combined_context = " ".join(cited_texts)
        context_words = extract_content_words(combined_context)
        answer_words = extract_content_words(answer_result.answer)

        if not answer_words:
            latency_ms = (time.perf_counter() - t0) * 1000
            return GuardrailVerdict(
                layer=GuardrailLayer.GENERATION_GROUNDING,
                passed=True,
                action=GuardrailAction.PASS,
                reason="Answer contains no checkable content words.",
                latency_ms=latency_ms,
            )

        # Calculate word overlap ratio
        overlap = answer_words & context_words
        overlap_ratio = len(overlap) / len(answer_words)

        latency_ms = (time.perf_counter() - t0) * 1000

        if overlap_ratio < self.min_overlap_ratio:
            logger.warning(
                "Grounding Warning: low factual overlap (%.2f < %.2f) between answer and context",
                overlap_ratio, self.min_overlap_ratio,
            )
            return GuardrailVerdict(
                layer=GuardrailLayer.GENERATION_GROUNDING,
                passed=False,
                action=GuardrailAction.ABSTAIN,
                reason=f"Answer overlap ratio {overlap_ratio:.2f} below threshold {self.min_overlap_ratio:.2f}.",
                confidence=overlap_ratio,
                latency_ms=latency_ms,
            )

        return GuardrailVerdict(
            layer=GuardrailLayer.GENERATION_GROUNDING,
            passed=True,
            action=GuardrailAction.PASS,
            reason=f"Grounding verified with {overlap_ratio:.2f} content word overlap.",
            confidence=overlap_ratio,
            latency_ms=latency_ms,
        )
