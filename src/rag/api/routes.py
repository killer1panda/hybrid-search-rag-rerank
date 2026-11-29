"""API route definitions for ingestion, hybrid search, rerank comparison, QA, and benchmarks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from rag.models import (
    CompareResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    RagAnswerRequest,
    RagAnswerResponse,
    SearchRequest,
    SearchResponse,
)
from rag.pipeline import HybridRAGPipeline

router = APIRouter()


def _get_pipeline(request: Request) -> HybridRAGPipeline:
    return request.app.state.pipeline


@router.get("/health", response_model=HealthResponse, tags=["system"])
def health(request: Request) -> HealthResponse:
    """Return service status and current index counts."""
    pipeline = _get_pipeline(request)
    stats = pipeline.stats()
    return HealthResponse(
        status="ok",
        vector_backend=stats["vector_backend"],
        indexed_chunks=stats["indexed_chunks"],
        indexed_documents=stats["indexed_documents"],
        embedding_model=stats["embedding_model"],
        cross_encoder_model=stats["cross_encoder_model"],
    )


@router.get("/documents", tags=["ingestion"])
def list_documents(request: Request) -> list[dict[str, Any]]:
    """List all currently indexed documents and their chunk counts."""
    return _get_pipeline(request).list_documents()


@router.get("/documents/{doc_id}", tags=["ingestion"])
def get_document(doc_id: str, request: Request) -> dict[str, Any]:
    """Return full document metadata and ordered chunks for inspection."""
    doc = _get_pipeline(request).get_document(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    return doc


@router.post("/ingest", response_model=IngestResponse, tags=["ingestion"])
def ingest_documents(payload: IngestRequest, request: Request) -> IngestResponse:
    """Chunk, embed, and upsert a batch of documents."""
    pipeline = _get_pipeline(request)
    return pipeline.ingest_documents(
        documents=payload.documents,
        replace_existing=payload.replace_existing,
    )


@router.post("/ingest/sample", response_model=IngestResponse, tags=["ingestion"])
def ingest_sample_corpus(request: Request) -> IngestResponse:
    """Re-ingest the built-in engineering knowledge base under data/corpus."""
    corpus_dir = Path("data/corpus")
    if not corpus_dir.exists():
        raise HTTPException(status_code=404, detail="Sample corpus directory not found.")
    return _get_pipeline(request).ingest_directory(corpus_dir, clear_first=True)


@router.post("/search", response_model=SearchResponse, tags=["retrieval"])
def search(payload: SearchRequest, request: Request) -> SearchResponse:
    """Execute retrieval in bm25, dense, hybrid, or hybrid_rerank mode."""
    return _get_pipeline(request).search(payload)


@router.post("/compare", response_model=CompareResponse, tags=["retrieval"])
def compare_before_after(payload: SearchRequest, request: Request) -> CompareResponse:
    """Compare Hybrid RRF rankings before and after Cross-Encoder reranking."""
    return _get_pipeline(request).compare(payload)


@router.post("/rag/answer", response_model=RagAnswerResponse, tags=["rag"])
def rag_answer(payload: RagAnswerRequest, request: Request) -> RagAnswerResponse:
    """Retrieve context and synthesize a citation-grounded answer."""
    return _get_pipeline(request).answer(
        query=payload.query,
        top_k=payload.top_k,
        mode=payload.mode,
        filters=payload.filters,
    )


@router.get("/benchmarks", tags=["evaluation"])
def get_benchmarks(request: Request) -> dict[str, Any]:
    """Return published Recall@K, MRR, and NDCG benchmark metrics."""
    pipeline = _get_pipeline(request)
    path = pipeline.settings.benchmark_results_path
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="Benchmark results not found. Run `python -m rag.eval.run_benchmark` first.",
        )
    return json.loads(path.read_text(encoding="utf-8"))
