"""
src/indexing/normalizer.py

Indic text normalization applied at BOTH index-build time and query time.
Uses indic-nlp-library for Unicode normalization of Indic scripts.
Must be applied consistently — inconsistent normalization is the #1 source
of embedding mismatch between indexed and queried text.
"""
from __future__ import annotations

import re
import unicodedata
import logging

logger = logging.getLogger(__name__)

# Try to load indic-nlp-library; gracefully degrade if unavailable
try:
    from indicnlp.normalize.indic_normalize import IndicNormalizerFactory
    _factory = IndicNormalizerFactory()
    _INDIC_NLP_AVAILABLE = True
    logger.debug("indic-nlp-library loaded successfully.")
except Exception as exc:
    _INDIC_NLP_AVAILABLE = False
    logger.warning("indic-nlp-library not available (%s) — falling back to basic normalization.", exc)

# Language code → indic-nlp-library language code mapping
_LANG_MAP = {
    "hi": "hi",   # Hindi
    "ta": "ta",   # Tamil
    "te": "te",   # Telugu
    "bn": "bn",   # Bengali
    "mr": "mr",   # Marathi
    "gu": "gu",   # Gujarati
    "kn": "kn",   # Kannada
    "ml": "ml",   # Malayalam
    "or": "or",   # Odia
    "pa": "pa",   # Punjabi
    "as": "as",   # Assamese
    "ne": "ne",   # Nepali
    "sa": "sa",   # Sanskrit
    "ur": "ur",   # Urdu
    "en": None,   # English — no Indic normalization needed
}


def normalize(text: str, language: str = "hi") -> str:
    """
    Normalize text:
    1. Unicode NFC normalization (always)
    2. Whitespace collapse (always)
    3. Indic script normalization via indic-nlp-library (when available + applicable)

    Apply at both index-build AND query time.
    """
    if not text:
        return ""

    # Step 1: Unicode NFC
    text = unicodedata.normalize("NFC", text)

    # Step 2: Whitespace collapse
    text = re.sub(r"\s+", " ", text).strip()

    # Step 3: Indic normalization
    indic_lang = _LANG_MAP.get(language.lower())
    if _INDIC_NLP_AVAILABLE and indic_lang is not None:
        try:
            normalizer = _factory.get_normalizer(indic_lang)
            text = normalizer.normalize(text)
            # Post-normalize whitespace again (normalizer can introduce spaces)
            text = re.sub(r"\s+", " ", text).strip()
        except Exception as exc:
            logger.debug("Indic normalization failed for lang=%s: %s", language, exc)

    return text
