"""
src/guardrails/output_guard.py

Output Guardrail Layer:
  1. PII Redaction (Email, Phone Numbers, Aadhaar/IDs, API Keys/Secrets).
  2. Profanity / Toxicity Sanitization.
"""
from __future__ import annotations

import logging
import re
import time
from typing import Optional

from src.models.guardrails import GuardrailAction, GuardrailLayer, GuardrailVerdict

logger = logging.getLogger(__name__)

# PII Regex Patterns
EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")
PHONE_PATTERN = re.compile(r"\b(?:\+?91[\-\s]?)?[6-9]\d{9}\b")
AADHAAR_PATTERN = re.compile(r"\b\d{4}[\s\-]\d{4}[\s\-]\d{4}\b")
API_KEY_PATTERN = re.compile(r"\b(?:sk|pk|api|key)_[a-zA-Z0-9_\-]{16,}\b", re.IGNORECASE)

# Profanity Patterns (English + Hindi)
PROFANITY_PATTERNS = [
    r"\b(fuck|shit|bitch|bastard|asshole)\b",
    r"(मादरचोद|बहनचोद|चूतिया|गांडू|भोसड़ीके)",
]


class OutputScrubber:
    """
    Sanitizes output text to remove PII and profane content before audio/text response.
    """

    def __init__(self):
        self.profanity_regexes = [re.compile(p, re.IGNORECASE) for p in PROFANITY_PATTERNS]

    def scrub(self, text: str) -> tuple[str, GuardrailVerdict]:
        t0 = time.perf_counter()
        sanitized = text
        redactions = []

        # 1. Redact Emails
        if EMAIL_PATTERN.search(sanitized):
            sanitized = EMAIL_PATTERN.sub("[ईमेल_गोपनीय]", sanitized)
            redactions.append("email")

        # 2. Redact Phone Numbers
        if PHONE_PATTERN.search(sanitized):
            sanitized = PHONE_PATTERN.sub("[फोन_नंबर_गोपनीय]", sanitized)
            redactions.append("phone")

        # 3. Redact Aadhaar / ID Numbers
        if AADHAAR_PATTERN.search(sanitized):
            sanitized = AADHAAR_PATTERN.sub("[पहचान_संख्या_गोपनीय]", sanitized)
            redactions.append("aadhaar_id")

        # 4. Redact API Keys / Tokens
        if API_KEY_PATTERN.search(sanitized):
            sanitized = API_KEY_PATTERN.sub("[API_KEY_REDACTED]", sanitized)
            redactions.append("api_key")

        # 5. Filter Profanity
        for p_regex in self.profanity_regexes:
            if p_regex.search(sanitized):
                sanitized = p_regex.sub("[अनुचित_शब्द]", sanitized)
                redactions.append("profanity")

        latency_ms = (time.perf_counter() - t0) * 1000

        action = GuardrailAction.REDACT if redactions else GuardrailAction.PASS
        reason = f"Redacted {len(redactions)} sensitive items ({', '.join(redactions)})" if redactions else "Clean output text."

        return sanitized, GuardrailVerdict(
            layer=GuardrailLayer.OUTPUT_SCRUB,
            passed=True,
            action=action,
            reason=reason,
            sanitized_text=sanitized,
            latency_ms=latency_ms,
            metadata={"redactions": redactions},
        )
