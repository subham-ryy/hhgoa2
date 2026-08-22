"""
src/retrieval/reranker.py

Adaptive reranker using BAAI/bge-reranker-v2-m3.
- Lazy-loaded: model is NOT loaded at import time.
- Only called on BORDERLINE confidence (score between LOW and HIGH thresholds).
- Never on the Tier-1 fast path (hot path stays hot).

Reranker scores (query, passage) pairs directly — much slower per call than
ANN but far more precise. We only ever run it on top-20 borderline results,
reducing to top-5 for the generation stage.

GPU-aware: uses the same effective_device from settings (FP16 on CUDA).
"""
from __future__ import annotations

import logging
import time

logger = logging.getLogger(__name__)

_reranker_instance = None  # module-level singleton


def _load_reranker(model_name: str, device: str):
    """Lazy-load bge-reranker-v2-m3 on first call."""
    global _reranker_instance
    if _reranker_instance is not None:
        return _reranker_instance

    logger.info("Loading reranker model: %s on %s ...", model_name, device)
    t0 = time.perf_counter()

    try:
        from FlagEmbedding import FlagReranker  # type: ignore

        use_fp16 = device != "cpu"
        model = FlagReranker(model_name, use_fp16=use_fp16, device=device)
        _reranker_instance = model
        elapsed = (time.perf_counter() - t0) * 1000
        logger.info("Reranker loaded in %.0f ms.", elapsed)
        return model

    except Exception as e:
        logger.error("Failed to load reranker: %s — falling back to score passthrough.", e)
        return None


class AdaptiveReranker:
    """
    Wraps bge-reranker-v2-m3 for borderline-confidence reranking.

    Usage:
        reranker = AdaptiveReranker(model_name=settings.reranker_model_name,
                                    device=settings.effective_device)
        # Only called when confidence gate says BORDERLINE:
        reranked = reranker.rerank(query, candidates, top_k=5)
    """

    def __init__(self, model_name: str, device: str):
        self.model_name = model_name
        self.device = device
        self._model = None  # lazy

    def _ensure_loaded(self):
        if self._model is None:
            self._model = _load_reranker(self.model_name, self.device)

    def rerank(
        self,
        query: str,
        candidates: list[dict],
        top_k: int = 5,
    ) -> tuple[list[dict], float]:
        """
        Rerank candidates by (query, passage_text) cross-encoder score.

        Args:
            query:      The query string.
            candidates: List of dicts with keys 'text', 'chunk_id', 'rrf_score', 'payload'.
            top_k:      Number of top results to return after reranking.

        Returns:
            (reranked_list[:top_k], rerank_latency_ms)
            Each dict gains a 'rerank_score' key.
        """
        if not candidates:
            return candidates, 0.0

        self._ensure_loaded()
        t0 = time.perf_counter()

        if self._model is None:
            # Reranker failed to load — return candidates sorted by rrf_score
            logger.warning("Reranker not available — returning RRF order unchanged.")
            for c in candidates:
                c["rerank_score"] = c.get("rrf_score", 0.0)
            reranked = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
            return reranked[:top_k], (time.perf_counter() - t0) * 1000

        # Build (query, passage) pairs
        pairs = [(query, c.get("text", "")) for c in candidates]

        try:
            scores = self._model.compute_score(pairs, normalize=True)
            if not isinstance(scores, list):
                scores = [scores]
        except Exception as e:
            logger.error("Reranker inference error: %s — falling back to RRF order.", e)
            scores = [c.get("rrf_score", 0.0) for c in candidates]

        # Attach scores and sort
        for c, s in zip(candidates, scores):
            c["rerank_score"] = float(s)

        reranked = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
        latency_ms = (time.perf_counter() - t0) * 1000
        logger.debug("Reranked %d → top %d in %.1f ms.", len(candidates), top_k, latency_ms)

        return reranked[:top_k], latency_ms
