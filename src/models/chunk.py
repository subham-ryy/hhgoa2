"""
src/models/chunk.py
Strict Pydantic v2 data models for chunks flowing through the indexing pipeline.
Every chunk that enters Qdrant must pass through these models — nothing as bare dicts.
"""
from __future__ import annotations

from enum import Enum
from typing import Optional
from uuid import uuid4

from pydantic import BaseModel, Field


class ChunkStrategy(str, Enum):
    """Which chunking strategy produced this chunk."""
    A = "A"   # Native passage-level
    B = "B"   # Sentence-window
    C = "C"   # Fixed-size token overlap (baseline)
    D = "D"   # Semantic cosine-drift
    E = "E"   # Parent-child hierarchical
    F = "F"   # Metadata-aware (applied on top of any strategy)
    G = "G"   # Cross-lingual dual indexing
    H = "H"   # Deduplication / canonicalization
    I = "I"   # QA semantic cache


class SourceVariant(str, Enum):
    """Whether this chunk came from the English or Translated passage field."""
    ENGLISH = "english"
    TRANSLATED = "translated"
    GOLD_ANSWER = "gold_answer"  # Strategy I cache entries


class ChunkMetadata(BaseModel):
    """
    All metadata carried alongside every chunk vector in Qdrant payload.
    Must be JSON-serialisable (Qdrant stores it as payload dict).
    """
    chunk_id: str = Field(default_factory=lambda: str(uuid4()))
    parent_query_id: str
    language: str                          # e.g. "hi", "ta", "te"
    query_type: str                        # DESCRIPTION / NUMERIC / PERSON / etc.
    is_selected: bool                      # gold passage flag from MS MARCO
    source_variant: SourceVariant
    token_count: int
    chunk_strategy: ChunkStrategy

    # Optional: points back to canonical chunk after dedup (Strategy H)
    canonical_chunk_id: Optional[str] = None


class Chunk(BaseModel):
    """
    A single indexable unit — text + its metadata.
    dense_vector and sparse_vector are populated by the embedder before upsert.
    """
    metadata: ChunkMetadata
    text: str

    # Populated after embedding — kept as Optional so the model is usable
    # before the embedding step without dummy zero-vectors.
    dense_vector: Optional[list[float]] = None
    sparse_indices: Optional[list[int]] = None   # sparse vector indices
    sparse_values: Optional[list[float]] = None  # sparse vector values

    class Config:
        # Allow mutation so the embedder can attach vectors in-place
        validate_assignment = True
