"""
src/retrieval/pipeline.py

RetrievalPipeline — orchestrates all Phase 2 retrieval stages:

    [1] BGE-M3 embed (dense + sparse)              ~15–25ms
    [2] QA cache lookup                            ~2–5ms   → Tier-1 fast exit if hit ≥ 0.92
    [3] Hybrid ANN: dense+sparse parallel           ~10–20ms
    [4] RRF fusion → top-20                        ~1ms
    [5] Confidence gate on fused top-1 score
        HIGH  → Tier-1 extractive exit
        BORD  → AdaptiveReranker top-20→top-5      ~10–20ms (borderline path only)
        LOW   → Tier-2 handoff
    [6] Return RetrievalResult with full telemetry

Every stage is timed with time.perf_counter().
The result includes a 'stage_ms' dict for the latency harness.

Async-first: use `await pipeline.run_async(query, language)` inside an event loop.
Sync wrapper: `pipeline.run(query, language)` — creates its own event loop.
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

from src.indexing.embedder import BGEM3Embedder
from src.indexing.normalizer import normalize
from src.retrieval.retriever import (
    HybridRetriever,
    QACacheRetriever,
    HIGH_THRESHOLD,
    BORDERLINE_LOW,
)
from src.retrieval.rrf import RRFResult, reciprocal_rank_fusion
from src.retrieval.reranker import AdaptiveReranker

logger = logging.getLogger(__name__)


class ConfidenceTier(str, Enum):
    QA_CACHE_HIT = "qa_cache_hit"       # cosine ≥ 0.92 → instant answer
    HIGH = "high"                        # fused score ≥ HIGH_THRESHOLD → Tier-1 extractive
    BORDERLINE = "borderline"            # triggers adaptive rerank
    LOW = "low"                          # Tier-2 generation or abstain


@dataclass
class RetrievalResult:
    # ── Tier determination ──────────────────────────────────────────────────
    tier: ConfidenceTier = ConfidenceTier.LOW

    # ── QA Cache (Tier-1 fast path) ─────────────────────────────────────────
    qa_cache_hit: bool = False
    qa_cache_score: float = 0.0
    gold_answer: str = ""

    # ── Passage results (Tier-1 extractive / Tier-2 input) ──────────────────
    top_passages: list[dict] = field(default_factory=list)   # dicts with text, chunk_id, score
    fused_top1_score: float = 0.0
    reranked: bool = False

    # ── Latency telemetry (ms) ───────────────────────────────────────────────
    stage_ms: dict[str, float] = field(default_factory=dict)
    total_ms: float = 0.0

    # ── Query metadata ───────────────────────────────────────────────────────
    query_normalized: str = ""
    language: str = ""


class RetrievalPipeline:
    """
    Full retrieval pipeline — Phase 2.

    Instantiate once; call run() or run_async() per query.
    The embedder is shared (already warm from Phase 1 indexing).
    """

    def __init__(
        self,
        embedder: BGEM3Embedder,
        qdrant_host: str = "localhost",
        qdrant_port: int = 6333,
        qdrant_grpc_port: int = 6334,
        reranker_model: Optional[str] = None,
        reranker_device: str = "cpu",
        high_threshold: float = HIGH_THRESHOLD,
        borderline_low: float = BORDERLINE_LOW,
        ann_top_k: int = 50,
        rrf_k: int = 60,
        rrf_top_n: int = 20,
        reranker_top_k: int = 5,
    ):
        self.embedder = embedder
        self.high_threshold = high_threshold
        self.borderline_low = borderline_low
        self.rrf_k = rrf_k
        self.rrf_top_n = rrf_top_n
        self.reranker_top_k = reranker_top_k

        self._qa_cache = QACacheRetriever(
            host=qdrant_host, port=qdrant_port, grpc_port=qdrant_grpc_port,
        )
        self._hybrid = HybridRetriever(
            host=qdrant_host, port=qdrant_port,
            grpc_port=qdrant_grpc_port, top_k=ann_top_k,
        )
        self._reranker: Optional[AdaptiveReranker] = (
            AdaptiveReranker(reranker_model, reranker_device)
            if reranker_model else None
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────────

    def run(self, query: str, language: str) -> RetrievalResult:
        """Sync entry point — wraps run_async in a new event loop."""
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # Inside an existing loop (e.g. Jupyter / FastAPI) — use nest_asyncio
                import nest_asyncio  # type: ignore
                nest_asyncio.apply()
            return loop.run_until_complete(self.run_async(query, language))
        except RuntimeError:
            return asyncio.run(self.run_async(query, language))

    async def run_async(self, query: str, language: str) -> RetrievalResult:
        """Async entry point — preferred path."""
        t_total = time.perf_counter()
        result = RetrievalResult(language=language)
        stage_ms: dict[str, float] = {}

        # ── [1] Normalize query ──────────────────────────────────────────────
        t = time.perf_counter()
        q_norm = normalize(query, language)
        result.query_normalized = q_norm
        stage_ms["normalize_ms"] = (time.perf_counter() - t) * 1000

        # ── [2] BGE-M3 embed (dense + sparse in one pass) ───────────────────
        t = time.perf_counter()
        embed_result = await asyncio.to_thread(self.embedder.embed, [q_norm], True)
        q_dense: list[float] = embed_result.dense_vectors[0].tolist()

        # Extract sparse vector for this query
        # EmbedResult.sparse_vectors is already [{indices: [...], values: [...]}]
        q_sparse: Optional[dict] = None
        if embed_result.sparse_vectors:
            sv = embed_result.sparse_vectors[0]
            if sv.get("indices"):
                q_sparse = sv
        stage_ms["embed_ms"] = (time.perf_counter() - t) * 1000

        # ── [3] QA cache lookup ──────────────────────────────────────────────
        t = time.perf_counter()
        qa_result = await self._qa_cache.lookup_async(language, q_dense)
        stage_ms["qa_cache_ms"] = (time.perf_counter() - t) * 1000

        if qa_result.hit:
            result.qa_cache_hit = True
            result.qa_cache_score = qa_result.score
            result.gold_answer = qa_result.gold_answer
            result.tier = ConfidenceTier.QA_CACHE_HIT
            result.fused_top1_score = qa_result.score
            result.stage_ms = stage_ms
            result.total_ms = (time.perf_counter() - t_total) * 1000
            logger.debug(
                "QA CACHE HIT  lang=%s  score=%.4f  total=%.1fms",
                language, qa_result.score, result.total_ms,
            )
            return result

        # ── [4] Hybrid ANN (dense + sparse in parallel) ──────────────────────
        hybrid = await self._hybrid.search_async(language, q_dense, q_sparse)
        stage_ms["dense_ann_ms"] = hybrid.dense_latency_ms
        stage_ms["sparse_ann_ms"] = hybrid.sparse_latency_ms
        stage_ms["hybrid_total_ms"] = hybrid.total_latency_ms

        # ── [5] RRF Fusion → top-20 ──────────────────────────────────────────
        t = time.perf_counter()
        fused: list[RRFResult] = reciprocal_rank_fusion(
            dense_hits=hybrid.dense_hits,
            sparse_hits=hybrid.sparse_hits,
            k=self.rrf_k,
            top_n=self.rrf_top_n,
        )
        stage_ms["rrf_ms"] = (time.perf_counter() - t) * 1000

        # Convert RRFResult list to passage dicts
        candidates = [
            {
                "chunk_id": r.chunk_id,
                "rrf_score": r.rrf_score,
                "dense_score": r.dense_score,
                "sparse_score": r.sparse_score,
                "text": r.payload.get("text", ""),
                "payload": r.payload,
                "is_selected": r.payload.get("is_selected", False),
                "chunk_strategy": r.payload.get("chunk_strategy", ""),
                "language": r.payload.get("language", language),
            }
            for r in fused
        ]

        top1_dense_score = fused[0].dense_score if fused else 0.0
        result.fused_top1_score = top1_dense_score

        # ── [6] Confidence gate ──────────────────────────────────────────────
        if top1_dense_score >= self.high_threshold:
            result.tier = ConfidenceTier.HIGH
            result.top_passages = candidates[:5]
            stage_ms["rerank_ms"] = 0.0

        elif top1_dense_score >= self.borderline_low:
            # Borderline → adaptive rerank
            result.tier = ConfidenceTier.BORDERLINE
            if self._reranker is not None:
                t = time.perf_counter()
                reranked_cands, rerank_ms = self._reranker.rerank(
                    q_norm, candidates, top_k=self.reranker_top_k
                )
                stage_ms["rerank_ms"] = rerank_ms
                result.top_passages = reranked_cands
                result.reranked = True
            else:
                # No reranker configured → return RRF top-5
                result.top_passages = candidates[:self.reranker_top_k]
                stage_ms["rerank_ms"] = 0.0

        else:
            result.tier = ConfidenceTier.LOW
            result.top_passages = candidates[:self.reranker_top_k]
            stage_ms["rerank_ms"] = 0.0

        result.stage_ms = stage_ms
        result.total_ms = (time.perf_counter() - t_total) * 1000

        logger.debug(
            "RETRIEVAL  lang=%s  tier=%s  top1=%.4f  total=%.1fms  stages=%s",
            language, result.tier.value, top1_dense_score,
            result.total_ms,
            {k: f"{v:.1f}" for k, v in stage_ms.items()},
        )

        return result
