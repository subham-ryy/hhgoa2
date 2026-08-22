"""
src/generation/tier1.py

Tier-1 Extractive Answerer.
Zero LLM cost, deterministic, sub-5ms assembly.

Two resolution modes:
  1. QA Cache Hit: returns verified gold answer directly from the MS MARCO dataset (100% precision).
  2. Extractive Top Passage: extracts the most relevant informative sentences from the top retrieved chunk.
"""
from __future__ import annotations

import logging
import time
from typing import Optional

from src.models.answer import AnswerResult, AnswerTier
from src.retrieval.pipeline import RetrievalResult, ConfidenceTier

logger = logging.getLogger(__name__)


def extract_informative_text(passage_text: str, query: str = "", max_sentences: int = 2) -> str:
    """
    Cleans and extracts top informative sentences from passage text.
    Prioritizes sentences that contain matching query keywords if query is provided.
    """
    cleaned = passage_text.strip()
    if not cleaned:
        return ""

    # Split into sentences using Indic and Latin delimiters
    delimiters = ["।", "\n", ". "]
    sentences = [cleaned]
    for d in delimiters:
        new_sents = []
        for s in sentences:
            new_sents.extend([part.strip() for part in s.split(d) if part.strip()])
        sentences = new_sents

    if not sentences:
        return cleaned

    if len(sentences) <= max_sentences:
        selected = sentences
    else:
        if query:
            import string
            punct = set(string.punctuation + "।॥؟،؛\n\r\t")
            query_words = set("".join(c if c not in punct else " " for c in query.lower()).split())
            stopwords = {"क्या", "कौन", "कहाँ", "कब", "कैसे", "कितना", "है", "हैं", "था", "थी", "थे", "का", "की", "के", "में", "से", "पर", "और", "या", "to", "is", "the", "what", "where", "how", "when", "why"}
            query_words = {w for w in query_words if len(w) >= 2 and w not in stopwords}
            
            scored_sents = []
            for idx, sent in enumerate(sentences):
                sent_words = set("".join(c if c not in punct else " " for c in sent.lower()).split())
                overlap = len(query_words & sent_words)
                scored_sents.append((overlap, -idx, sent))
            
            scored_sents.sort(reverse=True)
            # Pick top overlapping sentences, preserving original order
            top_picked = sorted(scored_sents[:max_sentences], key=lambda x: -x[1])
            selected = [x[2] for x in top_picked]
        else:
            selected = sentences[:max_sentences]

    # Rejoin with appropriate punctuation
    return "। ".join(selected) + "।" if any("।" in s for s in selected) else ". ".join(selected) + "."


def verify_content_match(query: str, passage_text: str) -> bool:
    """
    Verifies that the retrieved passage has sufficient semantic/keyword alignment with the query.
    Prevents false extractions when vector search retrieves a passage sharing only generic words.
    """
    import string
    punct = set(string.punctuation + "।॥؟،؛\n\r\t")
    stopwords = {
        "क्या", "कौन", "कहाँ", "कब", "कैसे", "कितना", "कितने", "किस", "किसे", "किसका", "किसकी", "किसके",
        "है", "हैं", "था", "थी", "थे", "का", "की", "के", "में", "से", "पर", "और", "या", "बताइए", "दीजिए",
        "to", "is", "the", "what", "where", "how", "when", "why", "who", "which", "are", "was", "were", "of", "in"
    }
    generic_attributes = {
        "राजधानी", "स्थान", "समय", "तारीख", "दूरी", "लंबाई", "ऊंचाई", "मुद्रा", "भाषा", "देश", "राज्य", "शहर",
        "नदी", "मौसम", "दबाव", "तापमान", "संस्थापक", "अध्यक्ष", "capital", "city", "state", "country", "river",
        "currency", "language", "founder", "president", "minister", "pressure", "temperature", "speed", "distance"
    }
    q_words = [w.strip() for w in "".join(c if c not in punct else " " for c in query.lower()).split()]
    content_tokens = [w for w in q_words if len(w) >= 2 and w not in stopwords]

    if not content_tokens:
        return True

    p_lower = passage_text.lower()
    matched = [token for token in content_tokens if token in p_lower]

    # Non-generic specific entity tokens
    specific_tokens = [token for token in content_tokens if token not in generic_attributes]
    if specific_tokens:
        # At least one specific entity token MUST match in the passage
        specific_matched = [t for t in specific_tokens if t in p_lower]
        if not specific_matched:
            return False

    match_ratio = len(matched) / len(content_tokens)
    return match_ratio >= 0.5


class Tier1Answerer:
    """
    Fast, deterministic Tier-1 answer generation.
    """

    def generate(self, query: str, retrieval: RetrievalResult) -> AnswerResult:
        t0 = time.perf_counter()

        # Mode 1: QA Cache Hit (Instant Gold Answer)
        if retrieval.qa_cache_hit and retrieval.gold_answer:
            latency_ms = (time.perf_counter() - t0) * 1000
            logger.debug("Tier-1 QA Cache Resolution: %s (%.2fms)", retrieval.gold_answer[:60], latency_ms)
            return AnswerResult(
                query=query,
                language=retrieval.language,
                answer=retrieval.gold_answer.strip(),
                tier=AnswerTier.TIER_1_QA_CACHE,
                grounded=True,
                citations=[f"qa_cache_{retrieval.language}"],
                confidence=retrieval.qa_cache_score,
                latency_ms=latency_ms,
                abstain=False,
                reason="Direct semantic match against verified QA cache.",
            )

        # Mode 2: Extractive Top Passage (Only if retrieval score meets confidence threshold & content matches)
        top1_dense = 0.0
        if retrieval.top_passages:
            top1_dense = float(retrieval.top_passages[0].get("dense_score", 0.0))

        if retrieval.top_passages and (retrieval.tier in (ConfidenceTier.HIGH, ConfidenceTier.BORDERLINE) or top1_dense >= 0.45):
            top = retrieval.top_passages[0]
            passage_text = top.get("text", "")
            chunk_id = top.get("chunk_id", "")

            # If confidence is borderline, verify content keyword overlap before extractive fallback
            if retrieval.tier == ConfidenceTier.BORDERLINE and not verify_content_match(query, passage_text):
                logger.info("Content match failed for query '%s' against top passage. Abstaining.", query)
            else:
                extracted = extract_informative_text(passage_text, query=query)
                latency_ms = (time.perf_counter() - t0) * 1000
                score = top.get("dense_score", top.get("rrf_score", retrieval.fused_top1_score))

                return AnswerResult(
                    query=query,
                    language=retrieval.language,
                    answer=extracted or passage_text,
                    tier=AnswerTier.TIER_1_EXTRACTIVE,
                    grounded=True,
                    citations=[chunk_id] if chunk_id else [],
                    confidence=float(score),
                    latency_ms=latency_ms,
                    abstain=False,
                    reason=f"Extracted directly from top passage (strategy: {top.get('chunk_strategy', 'N/A')}).",
                )

        # Mode 3: Low confidence / No relevant passages available -> Clean Abstain
        latency_ms = (time.perf_counter() - t0) * 1000
        abstain_text = (
            "क्षमा करें, उपलब्ध ज्ञानकोष में इस प्रश्न के लिए कोई प्रमाणित जानकारी नहीं मिली।"
            if retrieval.language == "hi"
            else "I could not find verified information in the knowledge base for this question."
        )
        return AnswerResult(
            query=query,
            language=retrieval.language,
            answer=abstain_text,
            tier=AnswerTier.ABSTAIN,
            grounded=True,
            citations=[],
            confidence=0.0,
            latency_ms=latency_ms,
            abstain=True,
            reason="Retrieval confidence is LOW (< 0.45) or content mismatch — no grounded passage available.",
        )
