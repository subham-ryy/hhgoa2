"""
src/models/stt.py
Strict Pydantic v2 data models for STT, audio streaming, and speculative retrieval.
Every stage in the audio-to-retrieval pipeline uses these structured models.
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel, Field


class STTEventType(str, Enum):
    SESSION_BEGIN = "session.begin"
    SPEECH_STARTED = "speech.started"
    INTERIM_TRANSCRIPT = "transcript.interim"
    FINAL_TRANSCRIPT = "transcript.final"
    SPEECH_ENDED = "speech.ended"
    ERROR = "error"


class SpeculativeState(str, Enum):
    IDLE = "idle"
    SPECULATIVE_RETRIEVAL = "speculative_retrieval"
    COMMITTED = "committed"
    CANCELLED = "cancelled"
    REUSED = "reused"


class TranscriptionWord(BaseModel):
    word: str
    start_time: float = 0.0
    end_time: float = 0.0
    confidence: float = 1.0


class TranscriptionEvent(BaseModel):
    event_id: str = Field(default_factory=lambda: str(uuid4()))
    event_type: STTEventType
    transcript: str = ""
    language: str = "hi"
    language_code: str = "hi-IN"
    confidence: float = 1.0
    is_final: bool = False
    speech_ended: bool = False
    latency_ms: float = 0.0
    words: list[TranscriptionWord] = Field(default_factory=list)
    raw_payload: dict[str, Any] = Field(default_factory=dict)


class AudioChunk(BaseModel):
    data: bytes
    is_last: bool = False
    sample_rate: int = 16000
    encoding: str = "linear16"


class SpeculativeRetrievalRecord(BaseModel):
    """Tracks a single speculative retrieval instance launched in the background."""
    task_id: str = Field(default_factory=lambda: str(uuid4()))
    partial_query: str
    triggered_at_ms: float
    completed_at_ms: Optional[float] = None
    cancelled: bool = False
    reused: bool = False
    result: Optional[Any] = None  # RetrievalResult from Phase 2


class SpeculativeSessionResult(BaseModel):
    """Final summary of a voice-to-retrieval session."""
    session_id: str = Field(default_factory=lambda: str(uuid4()))
    language: str = "hi"
    final_transcript: str = ""
    confidence: float = 1.0
    speech_duration_ms: float = 0.0
    stt_total_ms: float = 0.0
    speculative_tasks_count: int = 0
    speculative_reused: bool = False
    retrieval_tier: str = ""
    fused_top1_score: float = 0.0
    perceived_latency_ms: float = 0.0  # Time from speech end (VAD) to final answer
    total_latency_ms: float = 0.0      # Sequential total (if done without speculation)
    latency_saved_ms: float = 0.0      # Total time saved by speculative execution
    retrieval_result: Optional[Any] = None
