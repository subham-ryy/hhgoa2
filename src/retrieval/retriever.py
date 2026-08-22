"""
src/retrieval/retriever.py

Two retriever classes:

1. QACacheRetriever  — checks {lang}_qa_cache; returns gold answer if cosine ≥ 0.92.
2. HybridRetriever   — parallel dense + sparse HNSW (top-50 each) from {lang}_passages,
                       using asyncio.gather for concurrent Qdrant calls.

Both are sync-compatible but the HybridRetriever also exposes an async method
for use inside the async pipeline.

All latencies are returned in the result dicts for the latency-profiling harness.
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from qdrant_client import AsyncQdrantClient, QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue, SparseVector

logger = logging.getLogger(__name__)

# Collection name helpers (must match qdrant_store.py)
def _passages_name(lang: str) -> str:
    return f"{lang}_passages"

def _qa_cache_name(lang: str) -> str:
    return f"{lang}_qa_cache"

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"

# Confidence thresholds (calibrated empirically from BGE-M3 dense cosine distribution)
QA_CACHE_HIT_THRESHOLD = 0.92   # Tier-1 instant exit from cache (exact/near-exact question match)
HIGH_THRESHOLD = 0.60            # Tier-1 extractive exit from passages (calibrated against in-index P50=0.68)
BORDERLINE_LOW = 0.45            # Below this → Tier-2 generative or abstain


@dataclass
class QACacheResult:
    hit: bool = False
    score: float = 0.0
    gold_answer: str = ""
    query_text: str = ""
    chunk_id: str = ""
    latency_ms: float = 0.0


@dataclass
class HybridSearchResult:
    dense_hits: list[dict] = field(default_factory=list)
    sparse_hits: list[dict] = field(default_factory=list)
    dense_latency_ms: float = 0.0
    sparse_latency_ms: float = 0.0
    total_latency_ms: float = 0.0


# ─────────────────────────────────────────────────────────────────────────────
# QA Cache Retriever
# ─────────────────────────────────────────────────────────────────────────────

class QACacheRetriever:
    """
    Queries the {lang}_qa_cache Qdrant collection.
    Returns a Tier-1 fast-exit result if cosine similarity ≥ QA_CACHE_HIT_THRESHOLD.

    Uses gRPC transport (port 6334) for persistent HTTP/2 connections
    and lower per-request overhead vs REST.
    """

    def __init__(self, host: str = "localhost", port: int = 6333, grpc_port: int = 6334):
        self._client = QdrantClient(
            host=host, port=port, grpc_port=grpc_port, prefer_grpc=True, timeout=10.0,
        )
        self._async_client: Optional[AsyncQdrantClient] = None
        self._host = host
        self._port = port
        self._grpc_port = grpc_port

    def _get_async_client(self, host: str, port: int) -> AsyncQdrantClient:
        if self._async_client is None:
            self._async_client = AsyncQdrantClient(
                host=host, port=port, grpc_port=self._grpc_port, prefer_grpc=True, timeout=10.0,
            )
        return self._async_client

    def lookup(
        self,
        language: str,
        query_dense: list[float],
        threshold: float = QA_CACHE_HIT_THRESHOLD,
    ) -> QACacheResult:
        """Synchronous QA cache lookup."""
        t0 = time.perf_counter()
        name = _qa_cache_name(language)
        try:
            response = self._client.query_points(
                collection_name=name,
                query=query_dense,
                using=DENSE_VECTOR_NAME,
                limit=1,
                with_payload=True,
            )
        except Exception as e:
            logger.warning("QA cache lookup failed: %s", e)
            return QACacheResult(latency_ms=(time.perf_counter() - t0) * 1000)

        latency_ms = (time.perf_counter() - t0) * 1000

        if not response.points:
            return QACacheResult(latency_ms=latency_ms)

        top = response.points[0]
        score = top.score
        payload = top.payload or {}

        if score >= threshold:
            logger.debug("QA cache HIT  score=%.4f  chunk=%s  latency=%.1fms",
                         score, top.id, latency_ms)
            return QACacheResult(
                hit=True,
                score=score,
                gold_answer=payload.get("gold_answer", ""),
                query_text=payload.get("query_text", ""),
                chunk_id=str(top.id),
                latency_ms=latency_ms,
            )

        return QACacheResult(score=score, latency_ms=latency_ms)

    async def lookup_async(
        self,
        language: str,
        query_dense: list[float],
        threshold: float = QA_CACHE_HIT_THRESHOLD,
    ) -> QACacheResult:
        """Asynchronous QA cache lookup using non-blocking gRPC transport."""
        t0 = time.perf_counter()
        name = _qa_cache_name(language)
        client = self._get_async_client(self._host, self._port)
        try:
            response = await client.query_points(
                collection_name=name,
                query=query_dense,
                using=DENSE_VECTOR_NAME,
                limit=1,
                with_payload=True,
            )
        except Exception as e:
            logger.warning("Async QA cache lookup failed: %s", e)
            return QACacheResult(latency_ms=(time.perf_counter() - t0) * 1000)

        latency_ms = (time.perf_counter() - t0) * 1000

        if not response.points:
            return QACacheResult(latency_ms=latency_ms)

        top = response.points[0]
        score = top.score
        payload = top.payload or {}

        if score >= threshold:
            logger.debug("QA cache HIT  score=%.4f  chunk=%s  latency=%.1fms",
                         score, top.id, latency_ms)
            return QACacheResult(
                hit=True,
                score=score,
                gold_answer=payload.get("gold_answer", ""),
                query_text=payload.get("query_text", ""),
                chunk_id=str(top.id),
                latency_ms=latency_ms,
            )

        return QACacheResult(score=score, latency_ms=latency_ms)


# ─────────────────────────────────────────────────────────────────────────────
# Hybrid Retriever
# ─────────────────────────────────────────────────────────────────────────────

class HybridRetriever:
    """
    Parallel dense HNSW + sparse ANN search against {lang}_passages.

    Uses gRPC transport (port 6334) for persistent HTTP/2 connections.
    Async path (preferred): uses asyncio.gather for truly concurrent calls.
    Sync path: runs dense then sparse sequentially (fallback for non-async callers).
    """

    def __init__(self, host: str = "localhost", port: int = 6333,
                 grpc_port: int = 6334, top_k: int = 50):
        self._host = host
        self._port = port
        self._grpc_port = grpc_port
        self._top_k = top_k
        self._sync_client = QdrantClient(
            host=host, port=port, grpc_port=grpc_port, prefer_grpc=True, timeout=10.0,
        )
        self._async_client: Optional[AsyncQdrantClient] = None

    def _ensure_async(self) -> AsyncQdrantClient:
        if self._async_client is None:
            self._async_client = AsyncQdrantClient(
                host=self._host, port=self._port,
                grpc_port=self._grpc_port, prefer_grpc=True, timeout=10.0,
            )
        return self._async_client

    def _make_lang_filter(self, language: str) -> Filter:
        """Qdrant payload filter to pre-filter by language tag."""
        return Filter(
            must=[
                FieldCondition(
                    key="language",
                    match=MatchValue(value=language),
                )
            ]
        )

    # ── Async path (used by RetrievalPipeline) ──────────────────────────────

    async def search_async(
        self,
        language: str,
        query_dense: list[float],
        query_sparse: Optional[dict] = None,
    ) -> HybridSearchResult:
        """
        Fire dense + sparse queries in parallel via asyncio.gather.
        Returns HybridSearchResult with both hit lists and per-call latencies.
        """
        client = self._ensure_async()
        name = _passages_name(language)
        lang_filter = self._make_lang_filter(language)

        async def _dense_search() -> tuple[list[dict], float]:
            t = time.perf_counter()
            resp = await client.query_points(
                collection_name=name,
                query=query_dense,
                using=DENSE_VECTOR_NAME,
                query_filter=lang_filter,
                limit=self._top_k,
                with_payload=True,
            )
            ms = (time.perf_counter() - t) * 1000
            hits = [
                {
                    "chunk_id": str(p.id),
                    "score": p.score,
                    "payload": p.payload or {},
                    "text": (p.payload or {}).get("text", ""),
                }
                for p in resp.points
            ]
            return hits, ms

        async def _sparse_search() -> tuple[list[dict], float]:
            if query_sparse is None:
                return [], 0.0
            t = time.perf_counter()
            sv = SparseVector(
                indices=query_sparse.get("indices", []),
                values=query_sparse.get("values", []),
            )
            resp = await client.query_points(
                collection_name=name,
                query=sv,
                using=SPARSE_VECTOR_NAME,
                query_filter=lang_filter,
                limit=self._top_k,
                with_payload=True,
            )
            ms = (time.perf_counter() - t) * 1000
            hits = [
                {
                    "chunk_id": str(p.id),
                    "score": p.score,
                    "payload": p.payload or {},
                    "text": (p.payload or {}).get("text", ""),
                }
                for p in resp.points
            ]
            return hits, ms

        t_total = time.perf_counter()
        try:
            (dense_hits, dense_ms), (sparse_hits, sparse_ms) = await asyncio.gather(
                _dense_search(), _sparse_search()
            )
        except Exception as exc:
            # Handle collection not found (e.g., language not yet indexed)
            err_str = str(exc)
            if "NOT_FOUND" in err_str or "doesn't exist" in err_str:
                logger.warning(
                    "HybridSearch: collection not found for lang=%s — returning empty results. (%s)",
                    language, err_str.split("\n")[0],
                )
                return HybridSearchResult(
                    dense_hits=[], sparse_hits=[],
                    dense_latency_ms=0.0, sparse_latency_ms=0.0,
                    total_latency_ms=(time.perf_counter() - t_total) * 1000,
                )
            raise

        total_ms = (time.perf_counter() - t_total) * 1000

        logger.debug(
            "HybridSearch  lang=%s  dense=%d hits %.1fms  sparse=%d hits %.1fms  total=%.1fms",
            language, len(dense_hits), dense_ms, len(sparse_hits), sparse_ms, total_ms,
        )


        return HybridSearchResult(
            dense_hits=dense_hits,
            sparse_hits=sparse_hits,
            dense_latency_ms=dense_ms,
            sparse_latency_ms=sparse_ms,
            total_latency_ms=total_ms,
        )

    # ── Sync path (for scripts / tests without async context) ────────────────

    def search_sync(
        self,
        language: str,
        query_dense: list[float],
        query_sparse: Optional[dict] = None,
    ) -> HybridSearchResult:
        """Synchronous fallback: sequential dense then sparse."""
        name = _passages_name(language)
        lang_filter = self._make_lang_filter(language)

        # Dense
        t = time.perf_counter()
        resp = self._sync_client.query_points(
            collection_name=name,
            query=query_dense,
            using=DENSE_VECTOR_NAME,
            query_filter=lang_filter,
            limit=self._top_k,
            with_payload=True,
        )
        dense_ms = (time.perf_counter() - t) * 1000
        dense_hits = [
            {
                "chunk_id": str(p.id),
                "score": p.score,
                "payload": p.payload or {},
                "text": (p.payload or {}).get("text", ""),
            }
            for p in resp.points
        ]

        # Sparse
        sparse_hits: list[dict] = []
        sparse_ms = 0.0
        if query_sparse and query_sparse.get("indices"):
            t = time.perf_counter()
            sv = SparseVector(
                indices=query_sparse["indices"],
                values=query_sparse["values"],
            )
            resp = self._sync_client.query_points(
                collection_name=name,
                query=sv,
                using=SPARSE_VECTOR_NAME,
                query_filter=lang_filter,
                limit=self._top_k,
                with_payload=True,
            )
            sparse_ms = (time.perf_counter() - t) * 1000
            sparse_hits = [
                {
                    "chunk_id": str(p.id),
                    "score": p.score,
                    "payload": p.payload or {},
                    "text": (p.payload or {}).get("text", ""),
                }
                for p in resp.points
            ]

        total_ms = dense_ms + sparse_ms
        return HybridSearchResult(
            dense_hits=dense_hits,
            sparse_hits=sparse_hits,
            dense_latency_ms=dense_ms,
            sparse_latency_ms=sparse_ms,
            total_latency_ms=total_ms,
        )
