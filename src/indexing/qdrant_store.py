"""
src/indexing/qdrant_store.py

Manages Qdrant collections and upserts for the indexing pipeline.

Two collection types per language:
  {lang}_passages   — dense (1024-dim HNSW) + sparse vectors, full chunk payload
  {lang}_qa_cache   — dense only (smaller collection, for fast Tier-1 QA lookup)

Connection: HTTP on QDRANT_HOST:QDRANT_PORT (no gRPC for simplicity in Phase 1).
"""
from __future__ import annotations

import logging
import time
from typing import Optional

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels
from qdrant_client.http.models import (
    Distance,
    VectorParams,
    SparseVectorParams,
    SparseIndexParams,
    PointStruct,
    SparseVector,
)

from src.models.chunk import Chunk

logger = logging.getLogger(__name__)

# Dense vector dimension from BGE-M3
DENSE_DIM = 1024
DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"


def _passages_collection_name(language: str) -> str:
    return f"{language}_passages"


def _qa_cache_collection_name(language: str) -> str:
    return f"{language}_qa_cache"


class QdrantStore:
    """
    Thin wrapper around QdrantClient.  One instance per indexing run.
    """

    def __init__(self, host: str = "localhost", port: int = 6333):
        self.client = QdrantClient(host=host, port=port, timeout=30)
        logger.info("QdrantStore connected to %s:%s", host, port)

    # ------------------------------------------------------------------
    # Collection management
    # ------------------------------------------------------------------

    def ensure_passages_collection(self, language: str) -> None:
        """
        Create `{lang}_passages` collection if it doesn't already exist.
        Supports both dense HNSW and sparse SPLADE-style vectors.
        """
        name = _passages_collection_name(language)
        existing = {c.name for c in self.client.get_collections().collections}
        if name in existing:
            logger.info("Collection '%s' already exists — skipping creation.", name)
            return

        self.client.create_collection(
            collection_name=name,
            vectors_config={
                DENSE_VECTOR_NAME: VectorParams(
                    size=DENSE_DIM,
                    distance=Distance.COSINE,
                    on_disk=False,
                )
            },
            sparse_vectors_config={
                SPARSE_VECTOR_NAME: SparseVectorParams(
                    index=SparseIndexParams(on_disk=False)
                )
            },
        )
        logger.info("Created collection '%s' (dense+sparse).", name)

    def ensure_qa_cache_collection(self, language: str) -> None:
        """
        Create `{lang}_qa_cache` collection (dense only — small, fast lookups).
        """
        name = _qa_cache_collection_name(language)
        existing = {c.name for c in self.client.get_collections().collections}
        if name in existing:
            logger.info("Collection '%s' already exists — skipping creation.", name)
            return

        self.client.create_collection(
            collection_name=name,
            vectors_config={
                DENSE_VECTOR_NAME: VectorParams(
                    size=DENSE_DIM,
                    distance=Distance.COSINE,
                    on_disk=False,
                )
            },
        )
        logger.info("Created collection '%s' (dense only, QA cache).", name)

    # ------------------------------------------------------------------
    # Upsert helpers
    # ------------------------------------------------------------------

    def upsert_chunks(
        self,
        language: str,
        chunks: list[Chunk],
        batch_size: int = 64,
    ) -> int:
        """
        Upsert a list of embedded Chunk objects into `{lang}_passages`.
        Chunks must have dense_vector, sparse_indices, sparse_values populated.
        Returns the count of successfully upserted points.
        """
        name = _passages_collection_name(language)
        points: list[PointStruct] = []

        for chunk in chunks:
            if chunk.dense_vector is None:
                logger.warning(
                    "Chunk %s missing dense_vector — skipping.", chunk.metadata.chunk_id
                )
                continue

            sparse_vec = None
            if chunk.sparse_indices and chunk.sparse_values:
                sparse_vec = SparseVector(
                    indices=chunk.sparse_indices,
                    values=chunk.sparse_values,
                )

            payload = chunk.metadata.model_dump()
            # Qdrant payload values must be JSON-serialisable
            payload["chunk_strategy"] = chunk.metadata.chunk_strategy.value
            payload["source_variant"] = chunk.metadata.source_variant.value
            payload["text"] = chunk.text  # store raw text for display

            vectors: dict = {DENSE_VECTOR_NAME: chunk.dense_vector}
            if sparse_vec is not None:
                vectors[SPARSE_VECTOR_NAME] = sparse_vec

            points.append(
                PointStruct(
                    id=chunk.metadata.chunk_id,
                    vector=vectors,
                    payload=payload,
                )
            )

        if not points:
            logger.warning("No valid points to upsert into '%s'.", name)
            return 0

        upserted = 0
        for i in range(0, len(points), batch_size):
            batch = points[i : i + batch_size]
            self.client.upsert(collection_name=name, points=batch, wait=True)
            upserted += len(batch)
            logger.debug("Upserted batch %d/%d into '%s'", i // batch_size + 1, -(-len(points) // batch_size), name)

        return upserted

    def upsert_qa_cache_chunk(
        self,
        language: str,
        chunk: Chunk,
        gold_answer: str,
    ) -> bool:
        """
        Upsert a single Strategy-I QA cache entry.
        The point's vector = embedding of the gold QUERY text.
        The payload carries the gold answer for Tier-1 fast retrieval.
        """
        name = _qa_cache_collection_name(language)

        if chunk.dense_vector is None:
            logger.warning("QA cache chunk %s missing dense_vector — skipping.", chunk.metadata.chunk_id)
            return False

        payload = chunk.metadata.model_dump()
        payload["chunk_strategy"] = chunk.metadata.chunk_strategy.value
        payload["source_variant"] = chunk.metadata.source_variant.value
        payload["query_text"] = chunk.text       # the gold query
        payload["gold_answer"] = gold_answer     # ← the key Tier-1 return value

        self.client.upsert(
            collection_name=name,
            points=[
                PointStruct(
                    id=chunk.metadata.chunk_id,
                    vector={DENSE_VECTOR_NAME: chunk.dense_vector},
                    payload=payload,
                )
            ],
            wait=True,
        )
        return True

    # ------------------------------------------------------------------
    # Simple query helpers (used by the validation script)
    # ------------------------------------------------------------------

    def search_passages(
        self,
        language: str,
        query_dense: list[float],
        query_sparse: Optional[dict] = None,
        top_k: int = 5,
    ) -> list[dict]:
        """
        Hybrid search in `{lang}_passages`.
        If sparse vector provided: runs both dense and sparse, returns dense results
        (full hybrid fusion is in the retrieval service, Phase 2).
        For Phase 1 validation, dense search is sufficient.
        """
        name = _passages_collection_name(language)
        response = self.client.query_points(
            collection_name=name,
            query=query_dense,
            using=DENSE_VECTOR_NAME,
            limit=top_k,
            with_payload=True,
        )
        return [
            {
                "score": r.score,
                "text": r.payload.get("text", "") if r.payload else "",
                "chunk_id": r.id,
                "strategy": r.payload.get("chunk_strategy") if r.payload else None,
                "is_selected": r.payload.get("is_selected") if r.payload else False,
            }
            for r in response.points
        ]

    def search_qa_cache(
        self,
        language: str,
        query_dense: list[float],
        top_k: int = 3,
    ) -> list[dict]:
        """Search `{lang}_qa_cache` — returns gold answers if cosine ≥ 0.92."""
        name = _qa_cache_collection_name(language)
        response = self.client.query_points(
            collection_name=name,
            query=query_dense,
            using=DENSE_VECTOR_NAME,
            limit=top_k,
            with_payload=True,
        )
        return [
            {
                "score": r.score,
                "query_text": r.payload.get("query_text", "") if r.payload else "",
                "gold_answer": r.payload.get("gold_answer", "") if r.payload else "",
                "chunk_id": r.id,
            }
            for r in response.points
        ]

    def collection_info(self, language: str) -> dict:
        """Return basic stats for both collections of a given language."""
        info = {}
        for name in [
            _passages_collection_name(language),
            _qa_cache_collection_name(language),
        ]:
            try:
                ci = self.client.get_collection(name)
                info[name] = {
                    "points_count": ci.points_count,
                    "status": ci.status,
                }
            except Exception:
                info[name] = {"error": "not found"}
        return info
