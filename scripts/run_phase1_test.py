"""
scripts/run_phase1_test.py

Phase 1 validation script.
Downloads ONLY the Hindi validation parquet (hinval.parquet, ~461 MB) directly
using hf_hub_download — avoids pulling all 14 language files.

Dataset confirmed schema (from datasets-server API):
  source_lang, target_lang, meta, Answer, query_id, query_type,
  passages{English_passages, Translated_passages, is_selected},
  Eng_Query, Eng_Answer, query

Run from project root:
    python scripts/run_phase1_test.py

Requirements: Qdrant must be running on localhost:6333 (Docker).
"""
from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("phase1_test")

# --------------------------------------------------------------------------- #
# 1. Load config
# --------------------------------------------------------------------------- #
logger.info("Loading configuration ...")
from src.config import settings
logger.info("  Device            : %s (effective: %s)", settings.device, settings.effective_device)
logger.info("  Embedding model   : %s", settings.embedding_model_name)
logger.info("  Qdrant            : %s:%s", settings.qdrant_host, settings.qdrant_port)

# --------------------------------------------------------------------------- #
# 2. Download ONLY hinval.parquet (~461 MB) directly — no full dataset pull
# --------------------------------------------------------------------------- #
logger.info("\n=== STEP 1: Loading Hindi dataset (hinval.parquet only) ===")
import pandas as pd
from huggingface_hub import hf_hub_download

LANGUAGE = "hi"
N_ROWS = 200
HF_REPO = "ai4bharat/MSMARCO-XI"
HINDI_FILE = "validation/hinval.parquet"

logger.info("Downloading %s from %s ...", HINDI_FILE, HF_REPO)
logger.info("(First run ~461 MB; cached after that)")
t0 = time.perf_counter()
try:
    parquet_path = hf_hub_download(
        repo_id=HF_REPO,
        filename=HINDI_FILE,
        repo_type="dataset",
        local_dir="data/hinval",       # cache inside project
    )
    logger.info("Parquet downloaded/cached at: %s", parquet_path)
    df = pd.read_parquet(parquet_path)
    logger.info("Full parquet rows: %d", len(df))
    # Take first N_ROWS
    df = df.head(N_ROWS)
    rows = df.to_dict(orient="records")
except Exception as exc:
    logger.error("Failed to download/read parquet: %s", exc)
    sys.exit(1)

elapsed = (time.perf_counter() - t0) * 1000
logger.info("Loaded %d rows in %.0f ms", len(rows), elapsed)

# Quick schema sanity-check
sample = rows[0]
logger.info("Column keys: %s", list(sample.keys()))
logger.info("target_lang   : %s", sample.get("target_lang"))
logger.info("query (Hindi) : %.100s", str(sample.get("query", "")))
logger.info("Eng_Query     : %.100s", str(sample.get("Eng_Query", "")))
logger.info("Answer        : %.100s", str(sample.get("Answer", "")))
logger.info("query_type    : %s", sample.get("query_type"))
passages = sample.get("passages", {})
logger.info("passages keys : %s", list(passages.keys()) if isinstance(passages, dict) else type(passages))
logger.info("n_passages    : %d", len(passages.get("English_passages", [])) if isinstance(passages, dict) else 0)

# --------------------------------------------------------------------------- #
# 3. Run the indexing pipeline
# --------------------------------------------------------------------------- #
logger.info("\n=== STEP 2: Indexing pipeline ===")
from src.indexing.pipeline import IndexingPipeline
from src.indexing.embedder import BGEM3Embedder
from src.indexing.qdrant_store import QdrantStore

logger.info("Initialising BGE-M3 embedder (downloads ~2.2 GB weights on first run) ...")
embedder = BGEM3Embedder(
    model_name=settings.embedding_model_name,
    device=settings.effective_device,
    batch_size=settings.batch_size,
)

store = QdrantStore(host=settings.qdrant_host, port=settings.qdrant_port)

pipeline = IndexingPipeline(
    language=LANGUAGE,
    embedder=embedder,
    store=store,
)

logger.info("Running pipeline on %d rows ...", len(rows))
t_pipe = time.perf_counter()
stats = pipeline.process_rows(rows, embed_batch_size=settings.batch_size)
pipe_ms = (time.perf_counter() - t_pipe) * 1000

logger.info("\n--- Indexing stats ---")
for k, v in stats.items():
    logger.info("  %-35s %s", k, v)

# --------------------------------------------------------------------------- #
# 4. Verify collection sizes
# --------------------------------------------------------------------------- #
logger.info("\n=== STEP 3: Collection info ===")
info = store.collection_info(LANGUAGE)
for coll_name, coll_info in info.items():
    logger.info("  %s -> %s", coll_name, coll_info)

# Verify we have points
for coll_name, coll_info in info.items():
    pts = coll_info.get("points_count", 0)
    if pts == 0:
        logger.error("FAIL: Collection '%s' has 0 points — upsert may have failed.", coll_name)
    else:
        logger.info("PASS: Collection '%s' has %d points.", coll_name, pts)

# --------------------------------------------------------------------------- #
# 5. Fire 3 sample queries against both collections
# --------------------------------------------------------------------------- #
logger.info("\n=== STEP 4: Sample query retrieval ===")

SAMPLE_QUERIES = [
    "who was mahatma gandhi",
    "what is the capital of india",
    "when did india gain independence",
]

all_passed = True
for query in SAMPLE_QUERIES:
    logger.info("\nQuery: '%s'", query)

    try:
        q_result = embedder.embed([query])
        q_dense = q_result.dense_vectors[0].tolist()
    except Exception as exc:
        logger.error("  Embedding failed: %s", exc)
        all_passed = False
        continue

    # --- passages collection ---
    t_search = time.perf_counter()
    passage_hits = store.search_passages(language=LANGUAGE, query_dense=q_dense, top_k=3)
    search_ms = (time.perf_counter() - t_search) * 1000

    if not passage_hits:
        logger.warning("  WARN: No passage hits returned (%.1f ms)", search_ms)
        all_passed = False
    else:
        logger.info("  Passages (%.1f ms) — top score: %.4f", search_ms, passage_hits[0]["score"])
        for hit in passage_hits:
            logger.info(
                "    score=%.4f  strategy=%s  is_selected=%s  text=%.80s",
                hit["score"], hit["strategy"], hit["is_selected"], hit["text"],
            )

    # --- qa_cache collection ---
    t_qa = time.perf_counter()
    qa_hits = store.search_qa_cache(language=LANGUAGE, query_dense=q_dense, top_k=3)
    qa_ms = (time.perf_counter() - t_qa) * 1000

    logger.info("  QA cache (%.1f ms):", qa_ms)
    for hit in qa_hits:
        flag = "TIER-1 HIT" if hit["score"] >= 0.92 else "below threshold"
        logger.info(
            "    score=%.4f [%s]  gold_answer=%.80s",
            hit["score"], flag, hit["gold_answer"],
        )

# --------------------------------------------------------------------------- #
# 6. Summary
# --------------------------------------------------------------------------- #
logger.info("\n=== Phase 1 Validation %s ===", "PASSED" if all_passed else "COMPLETED (check warnings)")
logger.info("Total pipeline time : %.1f ms", stats.get("total_ms", 0))
logger.info("Embed time          : %.1f ms", stats.get("embed_ms", 0))
logger.info("Upsert time         : %.1f ms", stats.get("upsert_ms", 0))
logger.info("Passage chunks      : %s upserted", stats.get("passage_chunks_upserted", 0))
logger.info("QA cache entries    : %s upserted", stats.get("qa_cache_entries", 0))
logger.info("")
logger.info("Next: Phase 2 - Retrieval service (hybrid ANN + RRF + confidence gate)")
