"""
src/retrieval/rrf.py

Reciprocal Rank Fusion (RRF) with k=60.
Fuses two ranked lists (dense top-50, sparse top-50) into a single
merged ranking with deduplicated chunk IDs.

Pure Python — no dependencies. Runs in ~1ms for lists of length 50.

Reference: Cormack, Clarke, Buettcher (SIGIR 2009)
           score(d) = Σ 1 / (k + rank_i(d))
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RRFResult:
    """One entry in the RRF-fused result list."""

    chunk_id: str
    rrf_score: float
    payload: dict[str, Any] = field(default_factory=dict)
    dense_score: float = 0.0
    sparse_score: float = 0.0
    dense_rank: int = -1
    sparse_rank: int = -1


def reciprocal_rank_fusion(
    dense_hits: list[dict],
    sparse_hits: list[dict],
    k: int = 60,
    top_n: int = 20,
) -> list[RRFResult]:
    """
    Merge dense + sparse hit lists via RRF.

    Args:
        dense_hits:  List of dicts from qdrant_store.search_passages (dense).
                     Each must have: 'chunk_id' (str), 'score' (float), 'payload' (dict).
        sparse_hits: Same format, from sparse search.
        k:           RRF k-constant (default 60, standard).
        top_n:       Number of results to return (default 20).

    Returns:
        Sorted list of RRFResult (descending rrf_score), length ≤ top_n.
    """
    scores: dict[str, RRFResult] = {}

    # --- Dense pass ---
    for rank, hit in enumerate(dense_hits, start=1):
        cid = str(hit["chunk_id"])
        if cid not in scores:
            scores[cid] = RRFResult(
                chunk_id=cid,
                rrf_score=0.0,
                payload=hit.get("payload", {}),
                dense_score=hit.get("score", 0.0),
                dense_rank=rank,
            )
        else:
            scores[cid].dense_score = hit.get("score", 0.0)
            scores[cid].dense_rank = rank
        scores[cid].rrf_score += 1.0 / (k + rank)

    # --- Sparse pass ---
    for rank, hit in enumerate(sparse_hits, start=1):
        cid = str(hit["chunk_id"])
        if cid not in scores:
            scores[cid] = RRFResult(
                chunk_id=cid,
                rrf_score=0.0,
                payload=hit.get("payload", {}),
                sparse_score=hit.get("score", 0.0),
                sparse_rank=rank,
            )
        else:
            scores[cid].sparse_score = hit.get("score", 0.0)
            scores[cid].sparse_rank = rank
            # Preserve best payload (dense preferred if already set)
            if not scores[cid].payload:
                scores[cid].payload = hit.get("payload", {})
        scores[cid].rrf_score += 1.0 / (k + rank)

    # Sort descending by rrf_score
    fused = sorted(scores.values(), key=lambda x: x.rrf_score, reverse=True)
    return fused[:top_n]
