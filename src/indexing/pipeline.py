"""
src/indexing/pipeline.py

Main indexing pipeline: Dataset row → Chunks → Embeddings → Qdrant.

Processes one language partition at a time.
Applies normalizer → chunking router → Strategy G (dual) → Strategy I (QA cache)
→ embed → upsert.
"""
from __future__ import annotations

import logging
import time
from typing import Optional

from src.config import settings
from src.indexing.chunkers import ChunkingRouter, strategy_g, strategy_i
from src.indexing.embedder import BGEM3Embedder
from src.indexing.normalizer import normalize
from src.indexing.qdrant_store import QdrantStore
from src.models.chunk import Chunk, SourceVariant

logger = logging.getLogger(__name__)


class IndexingPipeline:
    """
    End-to-end indexing for one language.

    Usage:
        pipeline = IndexingPipeline(language="hi")
        pipeline.process_rows(rows)   # rows: list[dict] from HF dataset
    """

    def __init__(
        self,
        language: str,
        embedder: Optional[BGEM3Embedder] = None,
        store: Optional[QdrantStore] = None,
    ):
        self.language = language
        self.embedder = embedder or BGEM3Embedder(
            model_name=settings.embedding_model_name,
            device=settings.effective_device,
            batch_size=settings.batch_size,
        )
        self.store = store or QdrantStore(
            host=settings.qdrant_host,
            port=settings.qdrant_port,
        )
        self.router = ChunkingRouter()

        # Ensure collections exist
        self.store.ensure_passages_collection(language)
        self.store.ensure_qa_cache_collection(language)

    def process_rows(
        self,
        rows: list[dict],
        embed_batch_size: int = 32,
    ) -> dict:
        """
        Process a list of dataset rows and index them into Qdrant.

        Each row must have at minimum:
          query, query_id, query_type, Answer,
          passages: {is_selected: [], English_passages: [], Translated_passages: []}

        Returns a stats dict.
        """
        t_start = time.perf_counter()

        # --- Collect all passage chunks and QA cache entries ---
        passage_chunks: list[Chunk] = []
        qa_cache_pairs: list[tuple[Chunk, str]] = []  # (chunk, gold_answer)

        for row in rows:
            try:
                self._process_row(row, passage_chunks, qa_cache_pairs)
            except Exception as exc:
                logger.warning("Skipping row %s due to error: %s", row.get("query_id"), exc)

        logger.info(
            "Collected %d passage chunks and %d QA cache entries for language '%s'.",
            len(passage_chunks), len(qa_cache_pairs), self.language,
        )

        if not passage_chunks and not qa_cache_pairs:
            logger.warning("No chunks produced — check dataset rows.")
            return {"passage_chunks": 0, "qa_cache_entries": 0, "total_ms": 0}

        # --- Embed passage chunks ---
        t_embed = time.perf_counter()
        self._embed_chunks(passage_chunks, embed_batch_size)
        embed_ms = (time.perf_counter() - t_embed) * 1000
        logger.info("Embedded %d passage chunks in %.1f ms", len(passage_chunks), embed_ms)

        # --- Embed QA cache chunks ---
        qa_chunks_only = [c for c, _ in qa_cache_pairs]
        if qa_chunks_only:
            self._embed_chunks(qa_chunks_only, embed_batch_size)
            logger.info("Embedded %d QA cache entries", len(qa_chunks_only))

        # --- Upsert ---
        t_upsert = time.perf_counter()
        upserted_passages = self.store.upsert_chunks(
            self.language, passage_chunks
        )
        upserted_qa = 0
        for chunk, gold_answer in qa_cache_pairs:
            if chunk.dense_vector is not None:
                ok = self.store.upsert_qa_cache_chunk(self.language, chunk, gold_answer)
                if ok:
                    upserted_qa += 1
        upsert_ms = (time.perf_counter() - t_upsert) * 1000
        logger.info("Upserted in %.1f ms", upsert_ms)

        total_ms = (time.perf_counter() - t_start) * 1000
        return {
            "passage_chunks_produced": len(passage_chunks),
            "passage_chunks_upserted": upserted_passages,
            "qa_cache_entries": upserted_qa,
            "embed_ms": round(embed_ms, 1),
            "upsert_ms": round(upsert_ms, 1),
            "total_ms": round(total_ms, 1),
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _process_row(
        self,
        row: dict,
        passage_chunks: list[Chunk],
        qa_cache_pairs: list[tuple[Chunk, str]],
    ) -> None:
        query_id = str(row.get("query_id", "unknown"))
        query_type = str(row.get("query_type", "UNKNOWN"))
        gold_answer = str(row.get("Answer") or row.get("answer") or "")
        query_text = str(row.get("query") or row.get("Eng_Query") or "")

        passages_data = row.get("passages", {})
        if not isinstance(passages_data, dict):
            passages_data = {}

        is_selected_list: list = passages_data.get("is_selected", [])
        english_passages: list = passages_data.get("English_passages", [])
        translated_passages: list = passages_data.get("Translated_passages", [])

        # Normalize the gold query and answer
        query_text_norm = normalize(query_text, self.language)
        gold_answer_norm = normalize(gold_answer, self.language)

        # --- Strategy I: QA cache entry ---
        if query_text_norm and gold_answer_norm:
            qa_chunk = strategy_i(
                query_text=query_text_norm,
                gold_answer=gold_answer_norm,
                query_id=query_id,
                language=self.language,
                query_type=query_type,
            )
            if qa_chunk is not None:
                actual_gold_answer = qa_chunk.__dict__.get("gold_answer", gold_answer_norm)
                qa_cache_pairs.append((qa_chunk, actual_gold_answer))

        # --- Strategy G: Dual-language passage indexing ---
        n_passages = max(
            len(english_passages), len(translated_passages), len(is_selected_list)
        )

        for i in range(n_passages):
            is_selected = bool(is_selected_list[i]) if i < len(is_selected_list) else False
            en_text = str(english_passages[i]) if i < len(english_passages) else ""
            tr_text = str(translated_passages[i]) if i < len(translated_passages) else ""

            en_text = normalize(en_text, "en")
            tr_text = normalize(tr_text, self.language)

            if not en_text and not tr_text:
                continue

            dual_chunks = strategy_g(
                english_text=en_text,
                translated_text=tr_text,
                parent_query_id=query_id,
                language=self.language,
                query_type=query_type,
                is_selected=is_selected,
                router=self.router,
                embed_fn=None,  # Strategy D embed_fn added in Phase 2+
            )
            passage_chunks.extend(dual_chunks)

    def _embed_chunks(self, chunks: list[Chunk], batch_size: int) -> None:
        """Embed chunks in batches and attach vectors in-place."""
        texts = [c.text for c in chunks]

        for i in range(0, len(texts), batch_size):
            batch_chunks = chunks[i : i + batch_size]
            batch_texts = texts[i : i + batch_size]

            try:
                result = self.embedder.embed(batch_texts)
            except Exception as exc:
                logger.error("Embedding batch %d failed: %s — skipping batch.", i // batch_size, exc)
                continue

            for j, chunk in enumerate(batch_chunks):
                chunk.dense_vector = result.dense_vectors[j].tolist()
                if j < len(result.sparse_vectors):
                    sp = result.sparse_vectors[j]
                    chunk.sparse_indices = [int(k) for k in sp.get("indices", [])]
                    chunk.sparse_values = [float(v) for v in sp.get("values", [])]
