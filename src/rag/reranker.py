"""Cross-Encoder reranker for two-stage precision retrieval."""

from __future__ import annotations

from typing import Protocol

from rag.fusion import FusedCandidate
from rag.models import ScoredChunk


class Reranker(Protocol):
    """Protocol for second-stage query-document rerankers."""

    def rerank(
        self,
        query: str,
        candidates: list[FusedCandidate],
        top_k: int = 5,
    ) -> list[ScoredChunk]: ...


def _to_scored_chunk(
    candidate: FusedCandidate,
    final_rank: int,
    score: float,
    rerank_score: float | None = None,
) -> ScoredChunk:
    delta = (candidate.fusion_rank - final_rank) if rerank_score is not None else None
    return ScoredChunk(
        chunk_id=candidate.chunk.chunk_id,
        doc_id=candidate.chunk.doc_id,
        title=candidate.chunk.title,
        section=candidate.chunk.section,
        content=candidate.chunk.content,
        metadata=candidate.chunk.metadata,
        score=score,
        rank=final_rank,
        bm25_rank=candidate.bm25_rank,
        bm25_score=candidate.bm25_score,
        dense_rank=candidate.dense_rank,
        dense_score=candidate.dense_score,
        fusion_rank=candidate.fusion_rank,
        fusion_score=candidate.fusion_score,
        rerank_score=rerank_score,
        rank_delta=delta,
    )


class CrossEncoderReranker:
    """Lazy-loading HuggingFace Cross-Encoder reranker."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name, max_length=512)
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[FusedCandidate],
        top_k: int = 5,
    ) -> list[ScoredChunk]:
        if not candidates:
            return []
        model = self._get_model()
        pairs = [
            (
                query,
                f"{c.chunk.title} — {c.chunk.section}\n{c.chunk.content}"
                if c.chunk.section
                else f"{c.chunk.title}\n{c.chunk.content}",
            )
            for c in candidates
        ]
        raw_scores = model.predict(pairs, show_progress_bar=False)
        scored_pairs = sorted(
            zip(candidates, [float(s) for s in raw_scores]),
            key=lambda item: item[1],
            reverse=True,
        )[:top_k]

        return [
            _to_scored_chunk(
                candidate=cand,
                final_rank=idx,
                score=ce_score,
                rerank_score=ce_score,
            )
            for idx, (cand, ce_score) in enumerate(scored_pairs, start=1)
        ]


class LexicalOverlapReranker:
    """Lightweight deterministic reranker used in isolated unit tests."""

    def rerank(
        self,
        query: str,
        candidates: list[FusedCandidate],
        top_k: int = 5,
    ) -> list[ScoredChunk]:
        if not candidates:
            return []
        q_terms = set(query.lower().split())
        scored: list[tuple[FusedCandidate, float]] = []
        for cand in candidates:
            text_terms = set(f"{cand.chunk.title} {cand.chunk.section} {cand.chunk.content}".lower().split())
            overlap = len(q_terms & text_terms) / max(1, len(q_terms))
            score = overlap + 0.1 * cand.fusion_score
            scored.append((cand, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return [
            _to_scored_chunk(cand, final_rank=idx, score=sc, rerank_score=sc)
            for idx, (cand, sc) in enumerate(scored[:top_k], start=1)
        ]
