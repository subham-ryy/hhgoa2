"""
src/generation/router.py

AnswerGenerator / Two-Tier Orchestrator.
Routes incoming queries between Tier-1 (Extractive / QA Cache) and Tier-2 (Grounded Generative).

Routing Policy:
  - QA Cache Hit (cosine >= 0.92)  ──► Tier-1 (Instant verified gold answer, <5ms)
  - High Confidence Retrieval      ──► Tier-1 (Extractive top passage, <5ms)
  - Borderline / Low Confidence    ──► Tier-2 (Gemini Grounded Generation with Citations)
  - Tier-2 API Failure Fallback    ──► Tier-1 Best-effort fallback
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Optional

from src.generation.tier1 import Tier1Answerer
from src.generation.tier2 import Tier2Answerer
from src.models.answer import AnswerResult, AnswerTier
from src.retrieval.pipeline import ConfidenceTier, RetrievalResult

logger = logging.getLogger(__name__)


class AnswerGenerator:
    """
    Two-tier answering orchestrator.
    """

    def __init__(
        self,
        gemini_model: str = "gemini-3.6-flash",
        gemini_api_key: Optional[str] = None,
    ):
        self.tier1 = Tier1Answerer()
        self.tier2 = Tier2Answerer(model_name=gemini_model, api_key=gemini_api_key)

    async def generate_async(
        self,
        query: str,
        retrieval: RetrievalResult,
        force_tier2: bool = False,
    ) -> AnswerResult:
        """
        Orchestrates two-tier answer generation with automatic routing and fallback.
        """
        t0 = time.perf_counter()

        # Decision Gate 1: Tier-1 Fast Exit (QA Cache or High Confidence Extractive)
        if not force_tier2:
            if retrieval.tier == ConfidenceTier.QA_CACHE_HIT or retrieval.qa_cache_hit:
                logger.info("⚡ Routing to TIER-1 (QA Cache Hit)")
                return self.tier1.generate(query, retrieval)

            if retrieval.tier == ConfidenceTier.HIGH:
                logger.info("⚡ Routing to TIER-1 (High Confidence Extractive)")
                return self.tier1.generate(query, retrieval)

        # Decision Gate 2: Tier-2 Grounded Generative (Borderline / Low / Forced)
        logger.info("🧠 Routing to TIER-2 (Grounded Gemini Generation)")
        tier2_result = await self.tier2.generate_async(query, retrieval)

        # Decision Gate 3: Fallback Recovery if Tier-2 failed
        if tier2_result.tier == AnswerTier.FALLBACK:
            logger.warning("⚠️ Tier-2 failed — evaluating retrieval confidence for fallback")
            top1_dense = 0.0
            if retrieval.top_passages:
                top1_dense = float(retrieval.top_passages[0].get("dense_score", 0.0))

            if retrieval.tier == ConfidenceTier.LOW or (top1_dense < 0.45 and not retrieval.qa_cache_hit):
                logger.info("🛑 Retrieval confidence is LOW (< 0.45) — returning safe abstention rather than irrelevant extraction")
                abstain_text = (
                    "क्षमा करें, उपलब्ध ज्ञानकोष में इस प्रश्न के लिए कोई प्रमाणित जानकारी नहीं मिली।"
                    if retrieval.language == "hi"
                    else "I could not find verified information in the knowledge base for this question."
                )
                return AnswerResult(
                    query=query,
                    language=retrieval.language,
                    answer=abstain_text,
                    tier=AnswerTier.ABSTAIN,
                    grounded=True,
                    citations=[],
                    confidence=0.0,
                    latency_ms=(time.perf_counter() - t0) * 1000,
                    abstain=True,
                    reason="Retrieval confidence is LOW (< 0.45) and Tier-2 is unavailable.",
                )

            fallback_result = self.tier1.generate(query, retrieval)
            fallback_result.tier = AnswerTier.FALLBACK
            fallback_result.confidence = max(0.1, fallback_result.confidence * 0.7)  # Confidence penalty
            fallback_result.reason = f"Fallback from Tier-2 error: {tier2_result.reason}"
            fallback_result.latency_ms = (time.perf_counter() - t0) * 1000
            return fallback_result

        return tier2_result

    def generate(
        self,
        query: str,
        retrieval: RetrievalResult,
        force_tier2: bool = False,
    ) -> AnswerResult:
        """Sync wrapper."""
        return asyncio.run(self.generate_async(query, retrieval, force_tier2))
