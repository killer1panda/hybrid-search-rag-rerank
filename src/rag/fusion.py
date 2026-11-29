"""Score and rank fusion algorithms for hybrid retrieval."""

from __future__ import annotations

from dataclasses import dataclass, field

from rag.models import DocumentChunk, FusionMethod


@dataclass
class FusedCandidate:
    """Intermediate fused candidate retaining per-retriever diagnostics."""

    chunk: DocumentChunk
    fusion_score: float
    fusion_rank: int = 0
    bm25_rank: int | None = None
    bm25_score: float | None = None
    dense_rank: int | None = None
    dense_score: float | None = None
    extra: dict[str, float] = field(default_factory=dict)


def _min_max_normalize(pairs: list[tuple[DocumentChunk, float]]) -> dict[str, float]:
    if not pairs:
        return {}
    scores = [s for _, s in pairs]
    lo, hi = min(scores), max(scores)
    span = hi - lo
    if span <= 1e-9:
        return {c.chunk_id: 1.0 if s > 0 else 0.0 for c, s in pairs}
    return {c.chunk_id: (s - lo) / span for c, s in pairs}


def fuse_results(
    bm25_results: list[tuple[DocumentChunk, float]],
    dense_results: list[tuple[DocumentChunk, float]],
    method: FusionMethod = FusionMethod.RRF,
    rrf_k: int = 60,
    bm25_weight: float = 0.45,
    dense_weight: float = 0.55,
    top_k: int = 25,
) -> list[FusedCandidate]:
    """Fuse sparse BM25 and dense vector rankings into a unified candidate list."""
    candidates: dict[str, FusedCandidate] = {}

    bm25_norm = _min_max_normalize(bm25_results) if method == FusionMethod.WEIGHTED else {}
    dense_norm = _min_max_normalize(dense_results) if method == FusionMethod.WEIGHTED else {}

    for rank_idx, (chunk, score) in enumerate(bm25_results, start=1):
        entry = candidates.setdefault(chunk.chunk_id, FusedCandidate(chunk=chunk, fusion_score=0.0))
        entry.bm25_rank = rank_idx
        entry.bm25_score = score
        if method == FusionMethod.RRF:
            entry.fusion_score += bm25_weight * (1.0 / (rrf_k + rank_idx))
        else:
            entry.fusion_score += bm25_weight * bm25_norm.get(chunk.chunk_id, 0.0)

    for rank_idx, (chunk, score) in enumerate(dense_results, start=1):
        entry = candidates.setdefault(chunk.chunk_id, FusedCandidate(chunk=chunk, fusion_score=0.0))
        entry.dense_rank = rank_idx
        entry.dense_score = score
        if method == FusionMethod.RRF:
            entry.fusion_score += dense_weight * (1.0 / (rrf_k + rank_idx))
        else:
            entry.fusion_score += dense_weight * dense_norm.get(chunk.chunk_id, 0.0)

    ordered = sorted(
        candidates.values(),
        key=lambda item: (
            -item.fusion_score,
            -(item.dense_score or 0.0),
            -(item.bm25_score or 0.0),
            item.chunk.chunk_id,
        ),
    )[:top_k]

    for idx, item in enumerate(ordered, start=1):
        item.fusion_rank = idx

    return ordered
