"""
src/indexing/embedder.py

BGE-M3 embedder using FlagEmbedding (the official BAAI library).
A single forward pass returns:
  - dense_vector  : list[float] of dim 1024
  - sparse_vector : {indices: list[int], values: list[float]}  (SPLADE-style)

This is the ONLY way to get both dense and sparse from BGE-M3 in one call.
sentence-transformers does NOT expose the sparse head.

Usage:
    embedder = BGEM3Embedder()
    result = embedder.embed(["query text", "another text"])
    # result.dense_vectors   -> np.ndarray (N, 1024)
    # result.sparse_vectors  -> list of {indices, values} dicts
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class EmbedResult:
    dense_vectors: np.ndarray          # shape (N, 1024)
    sparse_vectors: list[dict]         # list of {"indices": [...], "values": [...]}
    latency_ms: float


class BGEM3Embedder:
    """
    Thin wrapper around FlagEmbedding.BGEM3FlagModel.
    Loads the model once; subsequent calls reuse the loaded weights.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        device: str = "cpu",
        batch_size: int = 16,
    ):
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._model = None

    def _load(self):
        if self._model is not None:
            return
        logger.info("Loading BGE-M3 model: %s on %s …", self.model_name, self.device)
        try:
            from FlagEmbedding import BGEM3FlagModel
            self._model = BGEM3FlagModel(
                self.model_name,
                use_fp16=(self.device != "cpu"),   # FP16 only on GPU
                device=self.device,
            )
            logger.info("BGE-M3 loaded successfully.")
        except Exception as exc:
            logger.error("Failed to load BGE-M3: %s", exc)
            raise

    def warm_up(self) -> float:
        """
        Run a single dummy inference to:
          1. Trigger CUDA kernel JIT compilation (~1.4s one-time cost)
          2. Boost GPU clock from idle (210 MHz) to compute frequency (2055 MHz)
          3. Warm the PyTorch memory allocator's caching

        Returns the warm-up latency in milliseconds.
        Call this ONCE at server startup, before accepting real requests.
        """
        self._load()
        dummy = "warm-up query for CUDA kernel compilation"
        t0 = time.perf_counter()
        self.embed([dummy], return_sparse=True)
        warmup_ms = (time.perf_counter() - t0) * 1000
        logger.info("BGE-M3 warm-up complete: %.0f ms (CUDA kernels compiled, GPU clock boosted)", warmup_ms)
        return warmup_ms

    def embed(
        self,
        texts: list[str],
        return_dense: bool = True,
        return_sparse: bool = True,
    ) -> EmbedResult:
        """
        Embed a batch of texts.  Returns both dense (1024-dim) and sparse vectors.
        """
        self._load()
        if not texts:
            raise ValueError("texts list must not be empty")

        t0 = time.perf_counter()
        output = self._model.encode(
            texts,
            batch_size=self.batch_size,
            return_dense=return_dense,
            return_sparse=return_sparse,
            return_colbert_vecs=False,   # ColBERT is optional; skip for now
        )
        latency_ms = (time.perf_counter() - t0) * 1000

        dense_vecs: np.ndarray = np.array(output["dense_vecs"])  # (N, 1024)

        # Convert sparse output: FlagEmbedding returns a list of dicts
        # {token_id: weight} — convert to {indices, values} for Qdrant
        sparse_vecs: list[dict] = []
        if return_sparse and "lexical_weights" in output:
            for lw in output["lexical_weights"]:
                indices = list(lw.keys())
                values = [float(lw[k]) for k in indices]
                sparse_vecs.append({"indices": indices, "values": values})
        else:
            # Fallback: empty sparse vectors (dense-only mode)
            sparse_vecs = [{"indices": [], "values": []} for _ in texts]

        logger.debug(
            "Embedded %d texts in %.1f ms (device=%s)", len(texts), latency_ms, self.device
        )
        return EmbedResult(
            dense_vectors=dense_vecs,
            sparse_vectors=sparse_vecs,
            latency_ms=latency_ms,
        )

    def embed_single(self, text: str) -> EmbedResult:
        """Convenience wrapper for single-text embedding (used at query time)."""
        return self.embed([text])

    def dense_only_fn(self):
        """
        Returns a callable (list[str]) -> np.ndarray suitable for passing to
        Strategy D as `embed_fn`.  Only computes dense vectors, no sparse.
        """
        def _fn(sentences: list[str]) -> np.ndarray:
            result = self.embed(sentences, return_dense=True, return_sparse=False)
            return result.dense_vectors
        return _fn
