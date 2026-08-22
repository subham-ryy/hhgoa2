"""
src/guardrails/retrieval_guard.py

Retrieval Guardrail Layer:
  1. Minimum Relevance Score Floor (pruning noisy / low-scoring chunks).
  2. Redundancy Suppression (Jaccard similarity dedup > 0.85).
"""
from __future__ import annotations

import logging
import time
from typing import Optional

from src.models.guardrails import GuardrailAction, GuardrailLayer, GuardrailVerdict

logger = logging.getLogger(__name__)


import re

def compute_jaccard_similarity(text1: str, text2: str) -> float:
    """Computes word-level Jaccard similarity between two texts after punctuation stripping."""
    w1 = set(re.findall(r"\w+", text1.lower()))
    w2 = set(re.findall(r"\w+", text2.lower()))
    if not w1 or not w2:
        return 0.0
    return len(w1 & w2) / len(w1 | w2)


class RetrievalFilter:
    """
    Filters and deduplicates candidate retrieval chunks before generation.
    """

    def __init__(
        self,
        min_score_floor: float = 0.005,
        dedup_threshold: float = 0.85,
    ):
        self.min_score_floor = min_score_floor
        self.dedup_threshold = dedup_threshold

    def filter_and_deduplicate(
        self,
        passages: list[dict],
    ) -> tuple[list[dict], GuardrailVerdict]:
        """
        Applies relevance floor and near-duplicate suppression to retrieved passages.
        """
        t0 = time.perf_counter()
        if not passages:
            latency_ms = (time.perf_counter() - t0) * 1000
            return [], GuardrailVerdict(
                layer=GuardrailLayer.RETRIEVAL_FILTER,
                passed=True,
                action=GuardrailAction.PASS,
                reason="No passages to filter.",
                latency_ms=latency_ms,
            )

        # 1. Minimum Score Floor Filter
        valid_score_passages = [
            p for p in passages
            if float(p.get("rrf_score", 0.0) or p.get("score", 0.0)) >= self.min_score_floor
        ]

        if not valid_score_passages:
            valid_score_passages = passages[:1]  # Keep at least top 1 if available

        # 2. Redundancy Suppression (Jaccard > dedup_threshold)
        deduped: list[dict] = []
        suppressed_count = 0

        for candidate in valid_score_passages:
            cand_text = candidate.get("text", "")
            is_redundant = False
            for existing in deduped:
                exist_text = existing.get("text", "")
                sim = compute_jaccard_similarity(cand_text, exist_text)
                if sim >= self.dedup_threshold:
                    is_redundant = True
                    suppressed_count += 1
                    break

            if not is_redundant:
                deduped.append(candidate)

        latency_ms = (time.perf_counter() - t0) * 1000
        logger.debug(
            "Retrieval Filter: %d input -> %d filtered/deduped (suppressed=%d in %.2fms)",
            len(passages), len(deduped), suppressed_count, latency_ms,
        )

        return deduped, GuardrailVerdict(
            layer=GuardrailLayer.RETRIEVAL_FILTER,
            passed=True,
            action=GuardrailAction.PASS,
            reason=f"Passed {len(deduped)} chunks (suppressed {suppressed_count} near-duplicates).",
            latency_ms=latency_ms,
            metadata={"initial_count": len(passages), "final_count": len(deduped)},
        )
