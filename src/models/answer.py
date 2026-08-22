"""
src/models/answer.py
Strict Pydantic v2 data models for Answer Generation (Tier-1 and Tier-2).
Every answer returned by the system adheres to these structured schemas.
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel, Field


class AnswerTier(str, Enum):
    TIER_1_QA_CACHE = "tier1_qa_cache"         # Instant gold answer from semantic cache (0 LLM, <5ms)
    TIER_1_EXTRACTIVE = "tier1_extractive"     # Extracted directly from top passage (0 LLM, <5ms)
    TIER_2_GENERATIVE = "tier2_generative"     # Tool-augmented grounded Gemini generation
    FALLBACK = "fallback"                      # Graceful fallback when Tier-2 fails
    ABSTAIN = "abstain"                        # Explicit grounded abstention (no context available)


class GroundedAnswerSchema(BaseModel):
    """Schema used to enforce structured output from Gemini."""
    answer: str = Field(description="The concise, direct answer in the requested language, grounded ONLY in the context passages.")
    citations: list[str] = Field(default_factory=list, description="List of exact Chunk IDs cited from the context.")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Confidence score from 0.0 to 1.0.")
    abstain: bool = Field(default=False, description="True if the context does not contain enough information to answer truthfully.")
    reason: str = Field(default="", description="Brief explanation of grounding or reason for abstention.")


class AnswerResult(BaseModel):
    """Structured result returned by the answer generator."""
    answer_id: str = Field(default_factory=lambda: str(uuid4()))
    query: str
    language: str = "hi"
    answer: str
    tier: AnswerTier
    grounded: bool = True
    citations: list[str] = Field(default_factory=list)
    confidence: float = 1.0
    latency_ms: float = 0.0
    abstain: bool = False
    reason: str = ""
    raw_response: Optional[dict[str, Any]] = None
