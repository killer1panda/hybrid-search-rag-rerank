"""Pydantic schemas for documents, chunks, search results, and evaluation."""

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class RetrievalMode(str, Enum):
    """Supported retrieval execution modes."""

    BM25 = "bm25"
    DENSE = "dense"
    HYBRID = "hybrid"
    HYBRID_RERANK = "hybrid_rerank"


class FusionMethod(str, Enum):
    """Supported rank/score fusion strategies."""

    RRF = "rrf"
    WEIGHTED = "weighted"


class DocumentInput(BaseModel):
    """Input document payload for ingestion."""

    doc_id: str | None = Field(
        default=None,
        description="Optional stable document identifier; derived from title if omitted.",
    )
    title: str = Field(..., min_length=1, max_length=300)
    content: str = Field(..., min_length=1)
    source: str = Field(default="manual", max_length=300)
    category: str = Field(default="general", max_length=100)
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentChunk(BaseModel):
    """A single chunk extracted from a source document."""

    chunk_id: str
    doc_id: str
    title: str
    section: str = ""
    content: str
    chunk_index: int
    metadata: dict[str, Any] = Field(default_factory=dict)


class IngestRequest(BaseModel):
    """Batch ingestion API payload."""

    documents: list[DocumentInput] = Field(..., min_length=1)
    replace_existing: bool = Field(
        default=True,
        description="If true, deletes existing chunks for matching doc_ids before upserting.",
    )


class IngestResponse(BaseModel):
    """Ingestion summary response."""

    documents_processed: int
    chunks_indexed: int
    doc_ids: list[str]
    elapsed_ms: float


class SearchRequest(BaseModel):
    """Search query payload."""

    query: str = Field(..., min_length=1, max_length=2000)
    mode: RetrievalMode = RetrievalMode.HYBRID_RERANK
    fusion: FusionMethod = FusionMethod.RRF
    top_k: int = Field(default=5, ge=1, le=50)
    candidate_k: int = Field(default=25, ge=5, le=200)
    dense_weight: float = Field(default=0.55, ge=0.0, le=1.0)
    bm25_weight: float = Field(default=0.45, ge=0.0, le=1.0)
    rrf_k: int = Field(default=60, ge=1, le=500)
    filters: dict[str, Any] | None = Field(
        default=None,
        description="Optional exact-match metadata filters, e.g. {'category': 'databases'}.",
    )


class ScoredChunk(BaseModel):
    """A retrieved chunk with detailed stage-by-stage scoring."""

    chunk_id: str
    doc_id: str
    title: str
    section: str
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    score: float
    rank: int
    bm25_rank: int | None = None
    bm25_score: float | None = None
    dense_rank: int | None = None
    dense_score: float | None = None
    fusion_rank: int | None = None
    fusion_score: float | None = None
    rerank_score: float | None = None
    rank_delta: int | None = Field(
        default=None,
        description="fusion_rank - final_rank (positive means promoted by reranker).",
    )


class StageTimings(BaseModel):
    """Latency breakdown across pipeline stages in milliseconds."""

    bm25_ms: float = 0.0
    dense_ms: float = 0.0
    fusion_ms: float = 0.0
    rerank_ms: float = 0.0
    generation_ms: float = 0.0
    total_ms: float = 0.0


class SearchResponse(BaseModel):
    """Search response containing ranked chunks and timing breakdown."""

    query: str
    mode: RetrievalMode
    fusion: FusionMethod
    total_candidates_considered: int
    results: list[ScoredChunk]
    timings: StageTimings


class CompareResponse(BaseModel):
    """Side-by-side comparison of Hybrid (before rerank) vs Hybrid + Cross-Encoder (after rerank)."""

    query: str
    before_rerank: list[ScoredChunk]
    after_rerank: list[ScoredChunk]
    promoted_chunks: list[str]
    timings: StageTimings


class RagAnswerRequest(BaseModel):
    """End-to-end RAG question answering payload."""

    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=4, ge=1, le=15)
    mode: RetrievalMode = RetrievalMode.HYBRID_RERANK
    filters: dict[str, Any] | None = None


class Citation(BaseModel):
    """Grounded citation referencing an indexed chunk."""

    citation_index: int
    chunk_id: str
    doc_id: str
    title: str
    section: str
    score: float


class RagAnswerResponse(BaseModel):
    """Grounded answer with citations and retrieval trace."""

    query: str
    answer: str
    generator_backend: str
    citations: list[Citation]
    retrieved_chunks: list[ScoredChunk]
    timings: StageTimings


class HealthResponse(BaseModel):
    """Service health and index statistics."""

    status: str
    vector_backend: str
    indexed_chunks: int
    indexed_documents: int
    embedding_model: str
    cross_encoder_model: str
