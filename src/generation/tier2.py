"""
src/generation/tier2.py

Tier-2 Grounded Generative Answerer using Google GenAI (Gemini 3.6 Flash).
Enforces strict grounding via structured JSON output, citation verification, and explicit abstention.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Optional

import google.genai as genai
from google.genai import types

from src.config import settings
from src.models.answer import AnswerResult, AnswerTier, GroundedAnswerSchema
from src.retrieval.pipeline import RetrievalResult

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_MODEL = "gemini-3.6-flash"


def build_grounded_prompt(query: str, language: str, passages: list[dict]) -> str:
    """
    Constructs a grounded prompt formatted with exact Chunk IDs.
    """
    passages_text = []
    for idx, p in enumerate(passages, start=1):
        cid = p.get("chunk_id", f"chunk-{idx}")
        text = p.get("text", "").strip()
        strat = p.get("chunk_strategy", "N/A")
        passages_text.append(f"[Chunk ID: {cid} | Strategy: {strat}]\n{text}")

    context_block = "\n\n".join(passages_text)

    prompt = f"""You are an accurate, strictly grounded AI assistant for a Voice RAG system.
Your job is to answer the user's question accurately using ONLY the provided context passages.

=== USER QUERY ===
Language: {language}
Question: {query}

=== RETRIEVED CONTEXT PASSAGES ===
{context_block}

=== STRICT INSTRUCTIONS ===
1. Answer the question directly, concisely, and truthfully in the same language as the query ({language}).
2. Ground your answer ONLY in the facts mentioned in the context passages above. DO NOT assume or extrapolate.
3. List the exact Chunk IDs you used in the 'citations' array.
4. If the context passages do NOT contain enough information to answer the question truthfully, set 'abstain' to true and explain in 'reason'.
5. Set confidence between 0.0 and 1.0 reflecting factual grounding certainty.
"""
    return prompt


class Tier2Answerer:
    """
    Tier-2 Grounded Answerer using Google Gemini API with Rate-Limit Circuit Breaker.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_GEMINI_MODEL,
        api_key: Optional[str] = None,
        temperature: float = 0.0,
        circuit_cooldown_seconds: float = 60.0,
    ):
        self.model_name = model_name
        self.api_key = api_key or settings.effective_google_api_key
        self.temperature = temperature
        self.circuit_cooldown_seconds = circuit_cooldown_seconds
        self._circuit_open_until: float = 0.0
        self._client: Optional[genai.Client] = None

    def _get_client(self) -> genai.Client:
        if self._client is None:
            if not self.api_key:
                raise ValueError("No Google API Key found! Set GOOGLE_API_KEY in .env")
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    @property
    def is_circuit_open(self) -> bool:
        """Returns True if the circuit breaker is currently tripped due to rate limiting."""
        return time.time() < self._circuit_open_until

    async def generate_async(
        self,
        query: str,
        retrieval: RetrievalResult,
        max_retries: int = 2,
    ) -> AnswerResult:
        """
        Asynchronously generates a grounded answer with citations using Gemini.
        Fast-fails if the rate-limit circuit breaker is active.
        """
        t0 = time.perf_counter()

        # Fast-fail gate: Circuit breaker active
        if self.is_circuit_open:
            remaining_s = max(0.0, self._circuit_open_until - time.time())
            latency_ms = (time.perf_counter() - t0) * 1000
            logger.warning(
                "⚡ Tier-2 Circuit Breaker OPEN (%.1fs remaining) — fast-failing to Tier-1 fallback (%.2fms)",
                remaining_s, latency_ms,
            )
            return AnswerResult(
                query=query,
                language=retrieval.language,
                answer="",
                tier=AnswerTier.FALLBACK,
                grounded=False,
                citations=[],
                confidence=0.0,
                latency_ms=latency_ms,
                abstain=False,
                reason=f"Tier-2 circuit breaker open (rate-limit active, cooldown {remaining_s:.1f}s)",
            )

        client = self._get_client()

        passages = retrieval.top_passages or []
        valid_chunk_ids = {p.get("chunk_id") for p in passages if p.get("chunk_id")}

        # If no passages retrieved, abstain immediately without LLM call
        if not passages:
            latency_ms = (time.perf_counter() - t0) * 1000
            return AnswerResult(
                query=query,
                language=retrieval.language,
                answer="मुझे इस प्रश्न के लिए कोई प्रमाणित संदर्भ नहीं मिला।" if retrieval.language == "hi" else "No grounded context passages were found to answer this query.",
                tier=AnswerTier.ABSTAIN,
                grounded=True,
                citations=[],
                confidence=0.0,
                latency_ms=latency_ms,
                abstain=True,
                reason="Zero passages retrieved.",
            )

        prompt = build_grounded_prompt(query, retrieval.language, passages)
        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=GroundedAnswerSchema,
            temperature=self.temperature,
        )

        last_error = None
        for attempt in range(1, max_retries + 1):
            try:
                # Run synchronous SDK generate_content in asyncio thread pool
                response = await asyncio.to_thread(
                    client.models.generate_content,
                    model=self.model_name,
                    contents=prompt,
                    config=config,
                )

                raw_text = response.text.strip()
                parsed = json.loads(raw_text)

                answer = parsed.get("answer", "").strip()
                citations = parsed.get("citations", [])
                confidence = float(parsed.get("confidence", 1.0))
                abstain = bool(parsed.get("abstain", False))
                reason = parsed.get("reason", "")

                # Citation validation: verify cited chunks exist in retrieved set
                valid_citations = [c for c in citations if c in valid_chunk_ids]
                is_grounded = bool(valid_citations) or abstain

                latency_ms = (time.perf_counter() - t0) * 1000

                tier = AnswerTier.ABSTAIN if abstain else AnswerTier.TIER_2_GENERATIVE

                logger.debug(
                    "Tier-2 Gemini Success | Tier: %s | Citations: %s | Latency: %.1fms",
                    tier.value, valid_citations, latency_ms,
                )

                return AnswerResult(
                    query=query,
                    language=retrieval.language,
                    answer=answer,
                    tier=tier,
                    grounded=is_grounded,
                    citations=valid_citations,
                    confidence=confidence,
                    latency_ms=latency_ms,
                    abstain=abstain,
                    reason=reason,
                    raw_response=parsed,
                )

            except Exception as e:
                last_error = str(e)
                err_lower = last_error.lower()
                is_rate_limit = "429" in last_error or "resource_exhausted" in err_lower or "quota" in err_lower

                if is_rate_limit:
                    # Trip circuit breaker and stop retries immediately
                    self._circuit_open_until = time.time() + self.circuit_cooldown_seconds
                    logger.error(
                        "🛑 Tier-2 Rate Limit hit (429/Quota). Tripping circuit breaker for %.0fs: %s",
                        self.circuit_cooldown_seconds, last_error,
                    )
                    break

                logger.warning("Tier-2 Gemini attempt %d failed: %s", attempt, last_error)
                if attempt < max_retries:
                    await asyncio.sleep(0.3)

        # On total failure, return a fallback object
        latency_ms = (time.perf_counter() - t0) * 1000
        logger.error("Tier-2 Gemini failed: %s", last_error)

        return AnswerResult(
            query=query,
            language=retrieval.language,
            answer="",
            tier=AnswerTier.FALLBACK,
            grounded=False,
            citations=[],
            confidence=0.0,
            latency_ms=latency_ms,
            abstain=False,
            reason=f"LLM generation failed: {last_error}",
        )
