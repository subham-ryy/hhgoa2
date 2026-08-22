"""
src/guardrails/manager.py

Unified Guardrails Manager coordinating:
  1. Input Guardrail (ASR quality, prompt injection, toxicity, domain).
  2. Retrieval Guardrail (relevance floor, near-duplicate suppression).
  3. Generation Guardrail (factual grounding check).
  4. Output Guardrail (PII redaction, profanity sanitization).
"""
from __future__ import annotations

import logging
import time
from typing import Optional

from src.guardrails.grounding_guard import GroundingChecker
from src.guardrails.input_guard import InputGuardrail
from src.guardrails.output_guard import OutputScrubber
from src.guardrails.retrieval_guard import RetrievalFilter
from src.models.answer import AnswerResult, AnswerTier
from src.models.guardrails import GuardrailAction, GuardrailLayer, GuardrailVerdict

logger = logging.getLogger(__name__)


class GuardrailManager:
    """
    Orchestrates guardrail verification across all phases of the Voice RAG pipeline.
    """

    def __init__(
        self,
        min_asr_confidence: float = 0.60,
        min_retrieval_score: float = 0.005,
        dedup_threshold: float = 0.85,
        grounding_overlap_threshold: float = 0.35,
    ):
        self.input_guard = InputGuardrail(min_confidence=min_asr_confidence)
        self.retrieval_guard = RetrievalFilter(
            min_score_floor=min_retrieval_score,
            dedup_threshold=dedup_threshold,
        )
        self.grounding_guard = GroundingChecker(min_overlap_ratio=grounding_overlap_threshold)
        self.output_guard = OutputScrubber()

    # 1. Input Gate
    def validate_input(self, transcript: str, confidence: float = 1.0) -> GuardrailVerdict:
        return self.input_guard.validate(transcript, confidence)

    # 2. Retrieval Gate
    def filter_retrieval(self, passages: list[dict]) -> tuple[list[dict], GuardrailVerdict]:
        return self.retrieval_guard.filter_and_deduplicate(passages)

    # 3. Grounding Gate
    def check_grounding(self, answer_result: AnswerResult, passages: list[dict]) -> GuardrailVerdict:
        return self.grounding_guard.check(answer_result, passages)

    # 4. Output Gate
    def scrub_output(self, text: str) -> tuple[str, GuardrailVerdict]:
        return self.output_guard.scrub(text)

    # 5. Full End-to-End Output Sanitization
    def sanitize_answer_result(
        self,
        answer_result: AnswerResult,
        retrieved_passages: list[dict],
    ) -> tuple[AnswerResult, list[GuardrailVerdict]]:
        """
        Runs Grounding Check + Output Scrubbing on a generated AnswerResult.
        """
        verdicts: list[GuardrailVerdict] = []

        # Check Grounding
        v_ground = self.check_grounding(answer_result, retrieved_passages)
        verdicts.append(v_ground)

        # If grounding failed and not already abstaining, convert to abstention
        if not v_ground.passed and answer_result.tier not in (AnswerTier.TIER_1_QA_CACHE, AnswerTier.TIER_1_EXTRACTIVE):
            logger.warning("Grounding check failed — overriding answer with safe abstention.")
            answer_result.tier = AnswerTier.ABSTAIN
            answer_result.abstain = True
            answer_result.grounded = False
            answer_result.answer = (
                "क्षमा करें, उपलब्ध संदर्भ में इस प्रश्न का प्रमाणित उत्तर नहीं है।"
                if answer_result.language == "hi"
                else "I don't have enough verified information in the context to answer this query."
            )
            answer_result.reason = f"Grounding check failed: {v_ground.reason}"

        # Scrub Output
        scrubbed_text, v_scrub = self.scrub_output(answer_result.answer)
        verdicts.append(v_scrub)
        answer_result.answer = scrubbed_text

        return answer_result, verdicts
