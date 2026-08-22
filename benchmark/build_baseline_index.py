"""
benchmark/build_baseline_index.py

Builds a separate Qdrant collection indexed ONLY with fixed-size chunking (Strategy C):
  - Collection name: hi_passages_baseline_c
  - Chunking: Strategy C (fixed 256 tokens, 64 token overlap) on translated passages only (no dual indexing, no sentence/semantic adaptive routing)
  - Dense + sparse vectors enabled for fair hybrid comparison
"""
from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import settings
from src.indexing.chunkers import strategy_c
from src.indexing.embedder import BGEM3Embedder
from src.indexing.normalizer import normalize
from src.indexing.qdrant_store import QdrantStore, DENSE_DIM, DENSE_VECTOR_NAME, SPARSE_VECTOR_NAME
from src.models.chunk import Chunk, SourceVariant
from qdrant_client.http.models import (
    Distance,
    VectorParams,
    SparseVectorParams,
    SparseIndexParams,
    PointStruct,
    SparseVector,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("build_baseline_index")

COLLECTION_NAME = "hi_passages_baseline_c"
LANGUAGE = "hi"
N_ROWS = 200

def build_baseline_collection():
    logger.info("=" * 60)
    logger.info("Building Strategy C Baseline Collection: %s", COLLECTION_NAME)
    logger.info("=" * 60)

    # 1. Connect to Qdrant
    store = QdrantStore(host=settings.qdrant_host, port=settings.qdrant_port)
    client = store.client

    # Recreate collection if exists
    existing = {c.name for c in client.get_collections().collections}
    if COLLECTION_NAME in existing:
        logger.info("Recreating collection '%s' ...", COLLECTION_NAME)
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config={
            DENSE_VECTOR_NAME: VectorParams(
                size=DENSE_DIM,
                distance=Distance.COSINE,
                on_disk=False,
            )
        },
        sparse_vectors_config={
            SPARSE_VECTOR_NAME: SparseVectorParams(
                index=SparseIndexParams(on_disk=False)
            )
        },
    )
    logger.info("Created collection '%s' (dense+sparse)", COLLECTION_NAME)

    # 2. Load dataset
    parquet_path = "data/hinval/validation/hinval.parquet"
    df = pd.read_parquet(parquet_path).head(N_ROWS)
    rows = df.to_dict(orient="records")
    logger.info("Loaded %d rows from %s", len(rows), parquet_path)

    # 3. Generate Strategy C chunks
    chunks: list[Chunk] = []
    for row in rows:
        query_id = str(row.get("query_id", "unknown"))
        query_type = str(row.get("query_type", "UNKNOWN"))
        passages_data = row.get("passages", {})
        if not isinstance(passages_data, dict):
            continue

        is_selected_list = passages_data.get("is_selected", [])
        tr_passages = passages_data.get("Translated_passages", [])

        for i, tr_text in enumerate(tr_passages):
            is_selected = bool(is_selected_list[i]) if i < len(is_selected_list) else False
            tr_norm = normalize(str(tr_text), LANGUAGE)
            if not tr_norm:
                continue

            c_chunks = strategy_c(
                text=tr_norm,
                parent_query_id=query_id,
                language=LANGUAGE,
                query_type=query_type,
                is_selected=is_selected,
                source_variant=SourceVariant.TRANSLATED,
                chunk_size=256,
                overlap=64,
            )
            chunks.extend(c_chunks)

    logger.info("Generated %d Strategy C baseline chunks", len(chunks))

    # 4. Embed chunks
    embedder = BGEM3Embedder(
        model_name=settings.embedding_model_name,
        device=settings.effective_device,
        batch_size=settings.batch_size,
    )
    embedder.warm_up()

    texts = [c.text for c in chunks]
    batch_size = settings.batch_size
    t_embed = time.perf_counter()

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        emb_res = embedder.embed(batch_texts, return_sparse=True)
        for j, (dense, sparse) in enumerate(zip(emb_res.dense_vectors, emb_res.sparse_vectors or [{}] * len(batch_texts))):
            idx = i + j
            chunks[idx].dense_vector = dense.tolist()
            if sparse and sparse.get("indices"):
                chunks[idx].sparse_indices = [int(x) for x in sparse["indices"]]
                chunks[idx].sparse_values = [float(x) for x in sparse["values"]]

    embed_ms = (time.perf_counter() - t_embed) * 1000
    logger.info("Embedded %d chunks in %.1f ms", len(chunks), embed_ms)

    # 5. Upsert to Qdrant
    points: list[PointStruct] = []
    for chunk in chunks:
        meta = chunk.metadata.model_dump(mode="json")
        payload = {"text": chunk.text, **meta}
        payload["chunk_strategy"] = chunk.metadata.chunk_strategy.value
        payload["source_variant"] = chunk.metadata.source_variant.value
        vectors = {DENSE_VECTOR_NAME: chunk.dense_vector}
        if chunk.sparse_indices and chunk.sparse_values:
            vectors[SPARSE_VECTOR_NAME] = SparseVector(
                indices=chunk.sparse_indices,
                values=chunk.sparse_values,
            )
        points.append(
            PointStruct(
                id=chunk.metadata.chunk_id,
                vector=vectors,
                payload=payload,
            )
        )

    t_up = time.perf_counter()
    upsert_batch = 100
    for i in range(0, len(points), upsert_batch):
        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points[i : i + upsert_batch],
        )
    upsert_ms = (time.perf_counter() - t_up) * 1000
    logger.info("Upserted %d points to '%s' in %.1f ms", len(points), COLLECTION_NAME, upsert_ms)

    info = client.get_collection(COLLECTION_NAME)
    logger.info("Collection '%s' ready | total points: %d", COLLECTION_NAME, info.points_count)

if __name__ == "__main__":
    build_baseline_collection()
