"""
src/models/guardrails.py
Strict Pydantic v2 data models for the multi-layer Guardrails architecture.
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel, Field


class GuardrailLayer(str, Enum):
    INPUT_ASR = "input_asr_quality"
    INPUT_SAFETY = "input_safety_moderation"
    INPUT_DOMAIN = "input_domain_relevance"
    RETRIEVAL_FILTER = "retrieval_relevance_dedup"
    GENERATION_GROUNDING = "generation_grounding_check"
    OUTPUT_SCRUB = "output_pii_profanity_scrub"


class GuardrailAction(str, Enum):
    PASS = "pass"
    BLOCK = "block"
    RETRY = "retry"
    ABSTAIN = "abstain"
    REDACT = "redact"


class GuardrailVerdict(BaseModel):
    """Result of running a guardrail check."""
    verdict_id: str = Field(default_factory=lambda: str(uuid4()))
    layer: GuardrailLayer
    passed: bool
    action: GuardrailAction
    reason: str = ""
    sanitized_text: Optional[str] = None
    confidence: float = 1.0
    latency_ms: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)
