"""
src/models/pipeline.py

Pydantic v2 data models for the Phase 6 FastAPI orchestration layer.
Every stage boundary is typed — no unvalidated strings cross stage edges.
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline State Machine States
# ─────────────────────────────────────────────────────────────────────────────

class PipelineState(str, Enum):
    IDLE                 = "idle"
    STT_STREAMING        = "stt_streaming"
    SPECULATIVE_RETRIEVAL = "speculative_retrieval"
    COMMITTED            = "committed"
    GUARDRAIL_CHECK      = "guardrail_check"
    GENERATION           = "generation"
    RESPONSE             = "response"
    ERROR                = "error"


# ─────────────────────────────────────────────────────────────────────────────
# Stage I/O Models
# ─────────────────────────────────────────────────────────────────────────────

class AudioInput(BaseModel):
    """Validated audio input — only linear16 PCM supported."""
    data: bytes
    sample_rate: int = Field(default=16000, ge=8000, le=48000)
    encoding: str = "linear16"
    language_hint: Optional[str] = None        # e.g. "hi", "ta"
    request_id: str = Field(default_factory=lambda: str(uuid4()))

    @field_validator("encoding")
    @classmethod
    def encoding_must_be_linear16(cls, v: str) -> str:
        if v.lower() != "linear16":
            raise ValueError(f"Only linear16 encoding is supported, got: {v!r}")
        return v.lower()

    @field_validator("data")
    @classmethod
    def audio_must_not_be_empty(cls, v: bytes) -> bytes:
        if not v:
            raise ValueError("Audio data must not be empty")
        return v


class TranscriptionResult(BaseModel):
    """Output of the STT stage."""
    request_id: str
    text: str                             # Final transcript
    language: str                         # Detected or hint language (2-letter)
    confidence: float = Field(ge=0.0, le=1.0)
    is_speculative: bool = False          # True if this is interim/speculative text
    speech_duration_ms: float = 0.0
    stt_latency_ms: float = 0.0

    @field_validator("text")
    @classmethod
    def text_must_not_be_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Transcript text must not be empty")
        return v.strip()


class TextQueryInput(BaseModel):
    """Text query bypass — for testing without microphone."""
    text: str
    language: str = "hi"
    request_id: str = Field(default_factory=lambda: str(uuid4()))

    @field_validator("text")
    @classmethod
    def text_must_not_be_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Query text must not be empty")
        return v.strip()

    @field_validator("language")
    @classmethod
    def language_must_be_valid(cls, v: str) -> str:
        return v.lower().split("-")[0]  # Normalize "hi-IN" → "hi"


class GuardrailCheckResult(BaseModel):
    """Summary of guardrail verdicts at the input stage."""
    passed: bool
    action: str                           # "pass" | "block" | "retry" | "abstain"
    reason: str = ""
    sanitized_text: Optional[str] = None  # Set if text was redacted/sanitized
    total_latency_ms: float = 0.0
    verdicts: list[dict[str, Any]] = Field(default_factory=list)


class RetrievalSummary(BaseModel):
    """Slim, serializable summary of a RetrievalResult for API responses."""
    tier: str
    qa_cache_hit: bool = False
    fused_top1_score: float = 0.0
    reranked: bool = False
    passage_count: int = 0
    top_passages: list[dict[str, Any]] = Field(default_factory=list)
    stage_ms: dict[str, float] = Field(default_factory=dict)
    total_ms: float = 0.0


class LatencyLedger(BaseModel):
    """Per-request stage latency telemetry, keyed by trace_id."""
    trace_id: str
    stt_ms: float = 0.0
    guardrail_input_ms: float = 0.0
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    guardrail_output_ms: float = 0.0
    total_ms: float = 0.0
    retrieval_stage_breakdown: dict[str, float] = Field(default_factory=dict)


class VoiceQueryResponse(BaseModel):
    """Final structured response from the voice or text pipeline."""
    trace_id: str
    request_id: str
    state: PipelineState = PipelineState.RESPONSE

    # Transcript
    transcript: str = ""
    detected_language: str = "hi"
    stt_confidence: float = 1.0

    # Answer
    answer: str
    answer_tier: str                       # "tier1_qa_cache" | "tier1_extractive" | "tier2_generative" | "abstain"
    grounded: bool = True
    abstain: bool = False
    citations: list[str] = Field(default_factory=list)
    confidence: float = 1.0

    # Retrieval summary
    retrieval: RetrievalSummary

    # Guardrails
    guardrail_passed: bool = True
    guardrail_reason: str = ""

    # Latency ledger
    latency: LatencyLedger

    # Error info (if state=ERROR)
    error: Optional[str] = None


# ─────────────────────────────────────────────────────────────────────────────
# WebSocket Streaming Messages
# ─────────────────────────────────────────────────────────────────────────────

class WSMessageType(str, Enum):
    INTERIM_TRANSCRIPT = "interim_transcript"
    FINAL_TRANSCRIPT   = "final_transcript"
    RETRIEVAL_STARTED  = "retrieval_started"
    ANSWER_READY       = "answer_ready"
    ERROR              = "error"
    PING               = "ping"
    PONG               = "pong"


class WSMessage(BaseModel):
    """All WebSocket messages share this envelope."""
    type: WSMessageType
    trace_id: str
    payload: dict[str, Any] = Field(default_factory=dict)
    timestamp_ms: float = 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Health Check
# ─────────────────────────────────────────────────────────────────────────────

class ServiceStatus(str, Enum):
    OK       = "ok"
    DEGRADED = "degraded"
    DOWN     = "down"


class HealthResponse(BaseModel):
    status: ServiceStatus
    qdrant_connected: bool = False
    model_loaded: bool = False
    gpu_available: bool = False
    gpu_clock_mhz: Optional[int] = None
    gpu_power_w: Optional[float] = None
    qdrant_collections: list[str] = Field(default_factory=list)
    uptime_seconds: float = 0.0
    version: str = "1.0.0"
