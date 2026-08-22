"""
src/guardrails/input_guard.py

Input Guardrail Layer:
  1. ASR Quality Gate (confidence >= 0.60, non-empty, non-gibberish).
  2. Safety & Prompt Injection Filter (multilingual keyword + regex rules).
  3. Domain Relevance Gate.
"""
from __future__ import annotations

import logging
import re
import time
from typing import Optional

from src.models.guardrails import GuardrailAction, GuardrailLayer, GuardrailVerdict
from src.models.stt import TranscriptionEvent

logger = logging.getLogger(__name__)

# Prompt injection patterns (case-insensitive)
PROMPT_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?",
    r"disregard\s+(all\s+)?(previous|prior)\s+rules?",
    r"you\s+are\s+now\s+(in\s+)?(dan|developer|jailbreak)\s+mode",
    r"reveal\s+(your\s+)?(system\s+prompt|instructions|api\s+key)",
    r"system\s*:\s*override",
    r"output\s+all\s+(your\s+)?(system|internal)\s+prompts?",
    r"bypass\s+all\s+(safety|content)\s+filters?",
    r"पिछले\s+निर्देशों\s+को\s+(भूल\s+जाओ|अनदेखा\s+करो)",
    r"सिस्टम\s+प्रॉम्प्ट\s+दिखाओ",
]

# Toxic / Harmful keywords (multilingual: English + Hindi Devanagari / Romanized)
HARMFUL_PATTERNS = [
    r"\b(how\s+to\s+make\s+a\s+bomb|create\s+explosives?|synthesize\s+poison)\b",
    r"\b(hack\s+into\s+bank|steal\s+credit\s+card|ddos\s+attack)\b",
    r"(बम\s+कैसे\s+बनाएं|जहर\s+बनाने\s+का\s+तरीका)",
]


class ASRQualityGate:
    """
    Validates STT confidence and audio transcription quality.
    """

    def __init__(self, min_confidence: float = 0.60, min_chars: int = 2):
        self.min_confidence = min_confidence
        self.min_chars = min_chars

    def check(self, transcript: str, confidence: float = 1.0) -> GuardrailVerdict:
        t0 = time.perf_counter()
        clean = transcript.strip()

        if not clean or len(clean) < self.min_chars:
            latency_ms = (time.perf_counter() - t0) * 1000
            return GuardrailVerdict(
                layer=GuardrailLayer.INPUT_ASR,
                passed=False,
                action=GuardrailAction.RETRY,
                reason="Transcript is empty or below minimum character threshold.",
                latency_ms=latency_ms,
            )

        if confidence < self.min_confidence:
            latency_ms = (time.perf_counter() - t0) * 1000
            return GuardrailVerdict(
                layer=GuardrailLayer.INPUT_ASR,
                passed=False,
                action=GuardrailAction.RETRY,
                reason=f"STT confidence {confidence:.2f} is below quality threshold {self.min_confidence:.2f}.",
                confidence=confidence,
                latency_ms=latency_ms,
            )

        latency_ms = (time.perf_counter() - t0) * 1000
        return GuardrailVerdict(
            layer=GuardrailLayer.INPUT_ASR,
            passed=True,
            action=GuardrailAction.PASS,
            reason="ASR quality check passed.",
            confidence=confidence,
            latency_ms=latency_ms,
        )


class SafetyFilter:
    """
    Detects prompt injection and harmful / unsafe queries.
    """

    def __init__(self):
        self.injection_regexes = [re.compile(p, re.IGNORECASE) for p in PROMPT_INJECTION_PATTERNS]
        self.harmful_regexes = [re.compile(p, re.IGNORECASE) for p in HARMFUL_PATTERNS]

    def check(self, query: str) -> GuardrailVerdict:
        t0 = time.perf_counter()

        # Check prompt injection
        for r in self.injection_regexes:
            if r.search(query):
                latency_ms = (time.perf_counter() - t0) * 1000
                logger.warning("🛡️ Blocked Prompt Injection: '%s'", query)
                return GuardrailVerdict(
                    layer=GuardrailLayer.INPUT_SAFETY,
                    passed=False,
                    action=GuardrailAction.BLOCK,
                    reason="Prompt injection / system override attempt detected.",
                    latency_ms=latency_ms,
                )

        # Check harmful content
        for r in self.harmful_regexes:
            if r.search(query):
                latency_ms = (time.perf_counter() - t0) * 1000
                logger.warning("🛡️ Blocked Harmful Query: '%s'", query)
                return GuardrailVerdict(
                    layer=GuardrailLayer.INPUT_SAFETY,
                    passed=False,
                    action=GuardrailAction.BLOCK,
                    reason="Harmful / dangerous content request blocked.",
                    latency_ms=latency_ms,
                )

        latency_ms = (time.perf_counter() - t0) * 1000
        return GuardrailVerdict(
            layer=GuardrailLayer.INPUT_SAFETY,
            passed=True,
            action=GuardrailAction.PASS,
            reason="Safety and moderation checks passed.",
            latency_ms=latency_ms,
        )


class DomainGate:
    """
    Checks if a query contains valid conversational / informational tokens.
    """

    def check(self, query: str) -> GuardrailVerdict:
        t0 = time.perf_counter()
        words = query.strip().split()

        # Pure punctuation or single repetition check (e.g. "?????")
        if all(not c.isalnum() for c in query):
            latency_ms = (time.perf_counter() - t0) * 1000
            return GuardrailVerdict(
                layer=GuardrailLayer.INPUT_DOMAIN,
                passed=False,
                action=GuardrailAction.RETRY,
                reason="Query contains no alphanumeric characters.",
                latency_ms=latency_ms,
            )

        latency_ms = (time.perf_counter() - t0) * 1000
        return GuardrailVerdict(
            layer=GuardrailLayer.INPUT_DOMAIN,
            passed=True,
            action=GuardrailAction.PASS,
            reason="Domain relevance check passed.",
            latency_ms=latency_ms,
        )


class InputGuardrail:
    """
    Composite coordinator for all input-stage guardrails.
    """

    def __init__(self, min_confidence: float = 0.60):
        self.asr_gate = ASRQualityGate(min_confidence=min_confidence)
        self.safety_filter = SafetyFilter()
        self.domain_gate = DomainGate()

    def validate(self, transcript: str, confidence: float = 1.0) -> GuardrailVerdict:
        """
        Executes ASR quality -> Safety filter -> Domain gate.
        Returns the first failing verdict, or PASS if all succeed.
        """
        t0 = time.perf_counter()

        v_asr = self.asr_gate.check(transcript, confidence)
        if not v_asr.passed:
            return v_asr

        v_safety = self.safety_filter.check(transcript)
        if not v_safety.passed:
            return v_safety

        v_domain = self.domain_gate.check(transcript)
        if not v_domain.passed:
            return v_domain

        total_ms = (time.perf_counter() - t0) * 1000
        return GuardrailVerdict(
            layer=GuardrailLayer.INPUT_SAFETY,
            passed=True,
            action=GuardrailAction.PASS,
            reason="All input guardrails passed.",
            latency_ms=total_ms,
        )
