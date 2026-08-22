"""
src/indexing/chunkers.py

Chunking strategies A, B, C, D, G, I as described in the build plan.
Each strategy takes raw passage data and returns a list[Chunk].

Strategy routing:
  token_count < 100            → Strategy A (already atomic)
  100 <= token_count < 300     → Strategy B (sentence-window)
  token_count >= 300           → Strategy D (semantic drift), fallback to C
"""
from __future__ import annotations

import re
import logging
from typing import Optional
from uuid import uuid4

import numpy as np

# NLTK sentence tokenizer — download on first use
try:
    import nltk
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    import nltk
    nltk.download("punkt_tab", quiet=True)
from nltk.tokenize import sent_tokenize

from src.models.chunk import Chunk, ChunkMetadata, ChunkStrategy, SourceVariant

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _token_count(text: str) -> int:
    """Whitespace-based token count — fast, language-agnostic."""
    return len(text.split())


def _normalize_whitespace(text: str) -> str:
    """Collapse multiple spaces/newlines into a single space."""
    return re.sub(r"\s+", " ", text).strip()


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 1.0  # treat zero-norm as identical to avoid spurious splits
    return float(np.dot(a, b) / (norm_a * norm_b))


def _make_metadata(
    *,
    parent_query_id: str,
    language: str,
    query_type: str,
    is_selected: bool,
    source_variant: SourceVariant,
    token_count: int,
    chunk_strategy: ChunkStrategy,
) -> ChunkMetadata:
    return ChunkMetadata(
        chunk_id=str(uuid4()),
        parent_query_id=parent_query_id,
        language=language,
        query_type=query_type,
        is_selected=is_selected,
        source_variant=source_variant,
        token_count=token_count,
        chunk_strategy=chunk_strategy,
    )


# ---------------------------------------------------------------------------
# Strategy A — Native passage-level (1 passage = 1 chunk)
# ---------------------------------------------------------------------------

def strategy_a(
    text: str,
    *,
    parent_query_id: str,
    language: str,
    query_type: str,
    is_selected: bool,
    source_variant: SourceVariant,
) -> list[Chunk]:
    text = _normalize_whitespace(text)
    if not text:
        return []
    return [
        Chunk(
            text=text,
            metadata=_make_metadata(
                parent_query_id=parent_query_id,
                language=language,
                query_type=query_type,
                is_selected=is_selected,
                source_variant=source_variant,
                token_count=_token_count(text),
                chunk_strategy=ChunkStrategy.A,
            ),
        )
    ]


# ---------------------------------------------------------------------------
# Strategy B — Sentence-window (3-sentence window, stride 2)
# ---------------------------------------------------------------------------

def strategy_b(
    text: str,
    *,
    parent_query_id: str,
    language: str,
    query_type: str,
    is_selected: bool,
    source_variant: SourceVariant,
    window: int = 3,
    stride: int = 2,
) -> list[Chunk]:
    text = _normalize_whitespace(text)
    if not text:
        return []

    # Use English punkt tokenizer as a reasonable approximation for Indic text;
    # indic-nlp-library sentence splitting can be added later per language.
    try:
        sentences = sent_tokenize(text)
    except Exception:
        sentences = text.split(". ")

    if len(sentences) <= window:
        # Short enough to treat as single chunk
        return strategy_a(
            text,
            parent_query_id=parent_query_id,
            language=language,
            query_type=query_type,
            is_selected=is_selected,
            source_variant=source_variant,
        )

    chunks: list[Chunk] = []
    for i in range(0, len(sentences) - window + 1, stride):
        window_text = " ".join(sentences[i : i + window])
        window_text = _normalize_whitespace(window_text)
        chunks.append(
            Chunk(
                text=window_text,
                metadata=_make_metadata(
                    parent_query_id=parent_query_id,
                    language=language,
                    query_type=query_type,
                    is_selected=is_selected,
                    source_variant=source_variant,
                    token_count=_token_count(window_text),
                    chunk_strategy=ChunkStrategy.B,
                ),
            )
        )
    return chunks


# ---------------------------------------------------------------------------
# Strategy C — Fixed-size token chunking (256 tokens, 64-token overlap)
# ---------------------------------------------------------------------------

def strategy_c(
    text: str,
    *,
    parent_query_id: str,
    language: str,
    query_type: str,
    is_selected: bool,
    source_variant: SourceVariant,
    chunk_size: int = 256,
    overlap: int = 64,
) -> list[Chunk]:
    text = _normalize_whitespace(text)
    if not text:
        return []

    words = text.split()
    if len(words) <= chunk_size:
        return strategy_a(
            text,
            parent_query_id=parent_query_id,
            language=language,
            query_type=query_type,
            is_selected=is_selected,
            source_variant=source_variant,
        )

    chunks: list[Chunk] = []
    step = chunk_size - overlap
    for i in range(0, len(words) - overlap, step):
        chunk_words = words[i : i + chunk_size]
        chunk_text = " ".join(chunk_words)
        chunks.append(
            Chunk(
                text=chunk_text,
                metadata=_make_metadata(
                    parent_query_id=parent_query_id,
                    language=language,
                    query_type=query_type,
                    is_selected=is_selected,
                    source_variant=source_variant,
                    token_count=len(chunk_words),
                    chunk_strategy=ChunkStrategy.C,
                ),
            )
        )
    return chunks


# ---------------------------------------------------------------------------
# Strategy D — Semantic cosine-drift chunking
# Requires sentence embeddings; accepts an optional `embed_fn` that maps
# List[str] → np.ndarray of shape (N, dim).  If embed_fn is None, falls
# back to Strategy C (safe for unit tests that don't load a model).
# ---------------------------------------------------------------------------

def strategy_d(
    text: str,
    *,
    parent_query_id: str,
    language: str,
    query_type: str,
    is_selected: bool,
    source_variant: SourceVariant,
    embed_fn=None,          # Callable[[list[str]], np.ndarray] | None
    drift_threshold: float = 0.55,
) -> list[Chunk]:
    text = _normalize_whitespace(text)
    if not text:
        return []

    if embed_fn is None:
        logger.debug("Strategy D: no embed_fn provided — falling back to Strategy C")
        return strategy_c(
            text,
            parent_query_id=parent_query_id,
            language=language,
            query_type=query_type,
            is_selected=is_selected,
            source_variant=source_variant,
        )

    try:
        sentences = sent_tokenize(text)
    except Exception:
        sentences = text.split(". ")

    if len(sentences) <= 2:
        return strategy_a(
            text,
            parent_query_id=parent_query_id,
            language=language,
            query_type=query_type,
            is_selected=is_selected,
            source_variant=source_variant,
        )

    # Embed all sentences in a single batch
    try:
        embeddings: np.ndarray = embed_fn(sentences)  # shape (N, dim)
    except Exception as exc:
        logger.warning("Strategy D: embedding failed (%s) — falling back to C", exc)
        return strategy_c(
            text,
            parent_query_id=parent_query_id,
            language=language,
            query_type=query_type,
            is_selected=is_selected,
            source_variant=source_variant,
        )

    # Walk sentence-by-sentence; start a new chunk when cosine similarity
    # between consecutive sentence embeddings drops below drift_threshold.
    chunks: list[Chunk] = []
    current_sentences: list[str] = [sentences[0]]

    for i in range(1, len(sentences)):
        sim = _cosine_sim(embeddings[i - 1], embeddings[i])
        if sim < drift_threshold:
            # Commit current window as a chunk
            chunk_text = " ".join(current_sentences)
            chunks.append(
                Chunk(
                    text=chunk_text,
                    metadata=_make_metadata(
                        parent_query_id=parent_query_id,
                        language=language,
                        query_type=query_type,
                        is_selected=is_selected,
                        source_variant=source_variant,
                        token_count=_token_count(chunk_text),
                        chunk_strategy=ChunkStrategy.D,
                    ),
                )
            )
            current_sentences = [sentences[i]]
        else:
            current_sentences.append(sentences[i])

    # Flush remaining sentences
    if current_sentences:
        chunk_text = " ".join(current_sentences)
        chunks.append(
            Chunk(
                text=chunk_text,
                metadata=_make_metadata(
                    parent_query_id=parent_query_id,
                    language=language,
                    query_type=query_type,
                    is_selected=is_selected,
                    source_variant=source_variant,
                    token_count=_token_count(chunk_text),
                    chunk_strategy=ChunkStrategy.D,
                ),
            )
        )

    return chunks if chunks else strategy_a(
        text,
        parent_query_id=parent_query_id,
        language=language,
        query_type=query_type,
        is_selected=is_selected,
        source_variant=source_variant,
    )


# ---------------------------------------------------------------------------
# Strategy G — Cross-lingual dual indexing
# Calls the routing strategy for both English and Translated variants,
# tagging source_variant correctly on each.
# ---------------------------------------------------------------------------

def strategy_g(
    english_text: str,
    translated_text: str,
    *,
    parent_query_id: str,
    language: str,
    query_type: str,
    is_selected: bool,
    router: "ChunkingRouter",
    embed_fn=None,
) -> list[Chunk]:
    chunks: list[Chunk] = []

    if english_text:
        english_chunks = router.route(
            english_text,
            parent_query_id=parent_query_id,
            language=language,
            query_type=query_type,
            is_selected=is_selected,
            source_variant=SourceVariant.ENGLISH,
            embed_fn=embed_fn,
        )
        # Stamp strategy = G on all produced chunks so we know they came from dual-indexing
        for c in english_chunks:
            c.metadata.chunk_strategy = ChunkStrategy.G
        chunks.extend(english_chunks)

    if translated_text and translated_text != english_text:
        translated_chunks = router.route(
            translated_text,
            parent_query_id=parent_query_id,
            language=language,
            query_type=query_type,
            is_selected=is_selected,
            source_variant=SourceVariant.TRANSLATED,
            embed_fn=embed_fn,
        )
        for c in translated_chunks:
            c.metadata.chunk_strategy = ChunkStrategy.G
        chunks.extend(translated_chunks)

    return chunks


# ---------------------------------------------------------------------------
# Strategy I — QA Semantic Cache
# Indexes gold query text → gold Answer, keyed for fast Tier-1 retrieval.
# These go into a separate `{lang}_qa_cache` Qdrant collection.
# ---------------------------------------------------------------------------

def strategy_i(
    query_text: str,
    gold_answer: str,
    *,
    query_id: str,
    language: str,
    query_type: str,
) -> Optional[Chunk]:
    """
    Returns a single Chunk whose `text` is the gold QUERY (used for embedding
    and similarity lookup) and whose metadata carries the gold answer in the
    text field.  We store the answer in `text` because Qdrant payload search
    is secondary; the primary retrieval is by query-embedding similarity.

    Callers should store the gold_answer in the Qdrant point payload as an
    additional field (not in the Chunk model itself to keep things clean).
    We return `gold_answer` as a second element via a wrapper namedtuple.
    """
    query_text = _normalize_whitespace(query_text)
    gold_answer = _normalize_whitespace(gold_answer)
    if not query_text or not gold_answer:
        return None

    chunk = Chunk(
        text=query_text,  # We EMBED the query text for similarity search
        metadata=ChunkMetadata(
            chunk_id=str(uuid4()),
            parent_query_id=query_id,
            language=language,
            query_type=query_type,
            is_selected=True,          # by definition, gold
            source_variant=SourceVariant.GOLD_ANSWER,
            token_count=_token_count(query_text),
            chunk_strategy=ChunkStrategy.I,
        ),
    )
    # Attach the gold answer as an extra attribute for the caller to store in payload
    chunk.__dict__["gold_answer"] = gold_answer
    return chunk


# ---------------------------------------------------------------------------
# ChunkingRouter — picks A / B / D based on passage length
# ---------------------------------------------------------------------------

class ChunkingRouter:
    """
    Routes each passage to the appropriate chunking strategy:
      token_count < 100   → A (already atomic)
      100 <= tc < 300     → B (sentence-window)
      tc >= 300           → D (semantic drift, falls back to C if no embed_fn)
    """

    def route(
        self,
        text: str,
        *,
        parent_query_id: str,
        language: str,
        query_type: str,
        is_selected: bool,
        source_variant: SourceVariant,
        embed_fn=None,
    ) -> list[Chunk]:
        tc = _token_count(text)

        if tc < 100:
            return strategy_a(
                text,
                parent_query_id=parent_query_id,
                language=language,
                query_type=query_type,
                is_selected=is_selected,
                source_variant=source_variant,
            )
        elif tc < 300:
            return strategy_b(
                text,
                parent_query_id=parent_query_id,
                language=language,
                query_type=query_type,
                is_selected=is_selected,
                source_variant=source_variant,
            )
        else:
            return strategy_d(
                text,
                parent_query_id=parent_query_id,
                language=language,
                query_type=query_type,
                is_selected=is_selected,
                source_variant=source_variant,
                embed_fn=embed_fn,
            )
