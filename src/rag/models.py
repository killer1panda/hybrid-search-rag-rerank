"""Pydantic schemas for documents, chunks, search results, and evaluation."""

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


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

    @field_validator("title", "content", "category", "source")
    @classmethod
    def _strip_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field cannot be blank or whitespace-only.")
        return cleaned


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
    skip_unchanged: bool = Field(
        default=True,
        description="If true, skips re-embedding documents whose content hash matches the index.",
    )
    chunk_size: int | None = Field(default=None, ge=150, le=4000)
    chunk_overlap: int | None = Field(default=None, ge=0, le=1000)


class IngestUrlRequest(BaseModel):
    """SSRF-guarded remote URL ingestion payload."""

    url: str = Field(..., min_length=8, max_length=2000)
    title: str | None = Field(default=None, max_length=300)
    category: str = Field(default="web", max_length=100)
    chunk_size: int | None = Field(default=None, ge=150, le=4000)
    chunk_overlap: int | None = Field(default=None, ge=0, le=1000)


class IngestResponse(BaseModel):
    """Ingestion summary response."""

    documents_processed: int
    documents_skipped: int = 0
    chunks_indexed: int
    doc_ids: list[str]
    elapsed_ms: float


class DeleteDocumentResponse(BaseModel):
    """Document deletion summary."""

    doc_id: str
    chunks_removed: int
    status: str = "deleted"


class SearchRequest(BaseModel):
    """Search query payload."""

    query: str = Field(..., min_length=1, max_length=2000)
    mode: RetrievalMode = RetrievalMode.HYBRID_RERANK
    fusion: FusionMethod = FusionMethod.RRF
    top_k: int = Field(default=5, ge=1, le=50)
    candidate_k: int = Field(default=25, ge=5, le=200)
    rerank_top_n: int | None = Field(default=None, ge=1, le=100)
    dense_weight: float = Field(default=0.55, ge=0.0, le=1.0)
    bm25_weight: float = Field(default=0.45, ge=0.0, le=1.0)
    rrf_k: int = Field(default=60, ge=1, le=500)
    deduplicate: bool = True
    expand_neighbors: bool = False
    max_chunks_per_doc: int | None = Field(default=None, ge=1, le=20)
    filters: dict[str, Any] | None = Field(
        default=None,
        description="Optional metadata filters, e.g. {'category': 'databases'} or list values.",
    )

    @field_validator("query")
    @classmethod
    def _clean_query(cls, value: str) -> str:
        cleaned = " ".join(value.split())
        if not cleaned:
            raise ValueError("Query cannot be empty.")
        return cleaned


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
    rerank_prob: float | None = Field(
        default=None,
        description="Sigmoid-calibrated probability [0,1] derived from Cross-Encoder logit.",
    )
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
    cache_hit: bool = False
    results: list[ScoredChunk]
    timings: StageTimings


class CompareResponse(BaseModel):
    """Side-by-side comparison of Hybrid (before rerank) vs Hybrid + Cross-Encoder (after rerank)."""

    query: str
    before_rerank: list[ScoredChunk]
    after_rerank: list[ScoredChunk]
    promoted_chunks: list[str]
    cache_hit: bool = False
    timings: StageTimings


class RagAnswerRequest(BaseModel):
    """End-to-end RAG question answering payload."""

    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=4, ge=1, le=15)
    mode: RetrievalMode = RetrievalMode.HYBRID_RERANK
    deduplicate: bool = True
    expand_neighbors: bool = False
    filters: dict[str, Any] | None = None

    @field_validator("query")
    @classmethod
    def _clean_query(cls, value: str) -> str:
        cleaned = " ".join(value.split())
        if not cleaned:
            raise ValueError("Query cannot be empty.")
        return cleaned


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
    abstained: bool = False
    verified_citations: list[int] = Field(default_factory=list)
    context_preview: list[str] = Field(default_factory=list)
    citations: list[Citation]
    retrieved_chunks: list[ScoredChunk]
    timings: StageTimings


class HealthResponse(BaseModel):
    """Service health and index statistics."""

    status: str
    vector_backend: str
    indexed_chunks: int
    vector_chunks: int = 0
    indexed_documents: int
    index_in_sync: bool = True
    embedding_model: str
    cross_encoder_model: str
    vocab_size: int = 0
    cache_hit_rate: float = 0.0
    uptime_seconds: float = 0.0
