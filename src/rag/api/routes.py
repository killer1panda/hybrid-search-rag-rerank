"""API route definitions for ingestion, hybrid search, rerank comparison, QA, and benchmarks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import httpx
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import PlainTextResponse

from rag.api.security import validate_safe_url, verify_api_token
from rag.chunking import slugify
from rag.models import (
    CompareResponse,
    DeleteDocumentResponse,
    DocumentInput,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    IngestUrlRequest,
    RagAnswerRequest,
    RagAnswerResponse,
    SearchRequest,
    SearchResponse,
)
from rag.pipeline import HybridRAGPipeline

router = APIRouter()

_MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MiB guard for multipart / URL payloads
_STREAM_CHUNK_BYTES = 65536


def _get_pipeline(request: Request) -> HybridRAGPipeline:
    return request.app.state.pipeline


def _invalidate_cache(request: Request) -> None:
    cache = getattr(request.app.state, "query_cache", None)
    if cache is not None:
        cache.invalidate()


@router.api_route("/health", methods=["GET", "HEAD"], response_model=HealthResponse, tags=["system"])
def health(request: Request, deep: bool = False) -> HealthResponse:
    """Return service status, index sync diagnostics, cache hit rate, and uptime."""
    pipeline = _get_pipeline(request)
    stats = pipeline.stats()
    if deep:
        _ = pipeline.bm25_index.search("healthcheck", top_k=1)
    cache = getattr(request.app.state, "query_cache", None)
    metrics = getattr(request.app.state, "metrics", None)
    return HealthResponse(
        status="ok" if stats["index_in_sync"] else "degraded",
        vector_backend=stats["vector_backend"],
        indexed_chunks=stats["indexed_chunks"],
        vector_chunks=stats["vector_chunks"],
        indexed_documents=stats["indexed_documents"],
        index_in_sync=stats["index_in_sync"],
        embedding_model=stats["embedding_model"],
        cross_encoder_model=stats["cross_encoder_model"],
        vocab_size=stats["vocab_size"],
        cache_hit_rate=cache.hit_rate if cache else 0.0,
        uptime_seconds=metrics.uptime_seconds if metrics else 0.0,
    )


@router.get("/metrics", response_class=PlainTextResponse, tags=["system"])
def prometheus_metrics(request: Request) -> str:
    """Expose Prometheus-compatible plain-text metrics."""
    pipeline = _get_pipeline(request)
    cache = request.app.state.query_cache
    metrics = request.app.state.metrics
    return metrics.prometheus_text(pipeline.stats(), cache.stats())


@router.get("/metrics/json", tags=["system"])
def metrics_json(request: Request) -> dict[str, Any]:
    """Return structured JSON telemetry for the dashboard."""
    pipeline = _get_pipeline(request)
    cache = request.app.state.query_cache
    metrics = request.app.state.metrics
    return metrics.snapshot(pipeline.stats(), cache.stats())


@router.get("/categories", tags=["ingestion"])
def list_categories(request: Request) -> dict[str, int]:
    """List distinct document categories and their document counts."""
    return _get_pipeline(request).get_categories()


@router.get("/corpus/projection", tags=["observability"])
def get_corpus_projection(
    request: Request,
    query: str | None = Query(default=None, max_length=2000),
) -> dict[str, Any]:
    """Return 3D SVD/PCA coordinates of indexed chunks and an optional live query vector."""
    return _get_pipeline(request).project_corpus_3d(query=query)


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


@router.get("/documents/{doc_id}/raw", response_class=PlainTextResponse, tags=["ingestion"])
def get_document_raw(doc_id: str, request: Request) -> str:
    """Reconstruct a Markdown view of an indexed document from its ordered chunks."""
    doc = _get_pipeline(request).get_document(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    lines = [f"# {doc['title']}", ""]
    last_section = None
    for chunk in doc["chunks"]:
        sec = chunk.get("section") or ""
        if sec and sec != last_section:
            lines.append(f"## {sec}")
            last_section = sec
        lines.append(chunk["content"])
        lines.append("")
    return "\n".join(lines).strip() + "\n"


@router.delete(
    "/documents/{doc_id}",
    response_model=DeleteDocumentResponse,
    dependencies=[Depends(verify_api_token)],
    tags=["ingestion"],
)
def delete_document(doc_id: str, request: Request) -> DeleteDocumentResponse:
    """Delete a document from both BM25 and the dense vector store."""
    res = _get_pipeline(request).delete_document(doc_id)
    if res is None:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    _invalidate_cache(request)
    return res


@router.post(
    "/ingest",
    response_model=IngestResponse,
    dependencies=[Depends(verify_api_token)],
    tags=["ingestion"],
)
def ingest_documents(payload: IngestRequest, request: Request) -> IngestResponse:
    """Chunk, embed, and upsert a batch of documents."""
    res = _get_pipeline(request).ingest_documents(
        documents=payload.documents,
        replace_existing=payload.replace_existing,
        skip_unchanged=payload.skip_unchanged,
        chunk_size=payload.chunk_size,
        chunk_overlap=payload.chunk_overlap,
    )
    _invalidate_cache(request)
    return res


@router.post(
    "/ingest/file",
    response_model=IngestResponse,
    dependencies=[Depends(verify_api_token)],
    tags=["ingestion"],
)
async def ingest_file(
    request: Request,
    file: Annotated[UploadFile, File(...)],
    title: Annotated[str | None, Form()] = None,
    category: Annotated[str, Form()] = "uploaded",
) -> IngestResponse:
    """Stream and ingest a .md or .txt file safely (max 5 MiB)."""
    filename = file.filename or "upload.md"
    if not filename.lower().endswith((".md", ".txt", ".markdown")):
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Upload a .md, .markdown, or .txt file.",
        )

    chunks_bytes: list[bytes] = []
    total = 0
    while True:
        buf = await file.read(_STREAM_CHUNK_BYTES)
        if not buf:
            break
        total += len(buf)
        if total > _MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="File exceeds 5 MiB upload size limit.",
            )
        chunks_bytes.append(buf)

    text = b"".join(chunks_bytes).decode("utf-8", errors="replace").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    resolved_title = (
        title.strip()
        if title and title.strip()
        else Path(filename).stem.replace("-", " ").replace("_", " ").title()
    )
    doc = DocumentInput(
        doc_id=slugify(resolved_title),
        title=resolved_title,
        content=text,
        source=f"upload/{filename}",
        category=category.strip() or "uploaded",
    )
    res = _get_pipeline(request).ingest_documents([doc], replace_existing=True, skip_unchanged=False)
    _invalidate_cache(request)
    return res


@router.post(
    "/ingest/url",
    response_model=IngestResponse,
    dependencies=[Depends(verify_api_token)],
    tags=["ingestion"],
)
def ingest_url(payload: IngestUrlRequest, request: Request) -> IngestResponse:
    """Fetch a public HTTP/HTTPS document with SSRF protection and ingest it."""
    try:
        safe_url = validate_safe_url(payload.url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        with httpx.Client(follow_redirects=False, timeout=10.0) as client:
            resp = client.get(safe_url)
            resp.raise_for_status()
            raw_bytes = resp.content[:_MAX_UPLOAD_BYTES]
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Failed to fetch URL: {exc}") from exc

    text = raw_bytes.decode("utf-8", errors="replace").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Fetched URL returned empty content.")

    resolved_title = payload.title.strip() if payload.title else safe_url.split("/")[-1] or safe_url
    doc = DocumentInput(
        doc_id=slugify(resolved_title),
        title=resolved_title[:300],
        content=text,
        source=safe_url[:300],
        category=payload.category,
    )
    res = _get_pipeline(request).ingest_documents(
        [doc],
        replace_existing=True,
        skip_unchanged=False,
        chunk_size=payload.chunk_size,
        chunk_overlap=payload.chunk_overlap,
    )
    _invalidate_cache(request)
    return res


@router.post(
    "/ingest/sample",
    response_model=IngestResponse,
    dependencies=[Depends(verify_api_token)],
    tags=["ingestion"],
)
def ingest_sample_corpus(request: Request) -> IngestResponse:
    """Re-ingest the built-in engineering knowledge base under data/corpus."""
    corpus_dir = Path("data/corpus")
    if not corpus_dir.exists():
        raise HTTPException(status_code=404, detail="Sample corpus directory not found.")
    res = _get_pipeline(request).ingest_directory(corpus_dir, clear_first=True)
    _invalidate_cache(request)
    return res


@router.post(
    "/index/clear",
    dependencies=[Depends(verify_api_token)],
    tags=["ingestion"],
)
def clear_index(request: Request) -> dict[str, str]:
    """Clear all chunks from BM25 and the vector store."""
    _get_pipeline(request).clear()
    _invalidate_cache(request)
    return {"status": "cleared"}


@router.post("/search", response_model=SearchResponse, tags=["retrieval"])
def search(payload: SearchRequest, request: Request) -> SearchResponse:
    """Execute retrieval in bm25, dense, hybrid, or hybrid_rerank mode."""
    cache = request.app.state.query_cache
    history = request.app.state.query_history
    metrics = request.app.state.metrics

    metrics.observe_retrieval(payload.mode.value)
    cache_key = cache.make_key("search", payload.model_dump(mode="json"))
    cached = cache.get(cache_key)
    if cached is not None:
        resp = cached.model_copy(update={"cache_hit": True})
        history.record(
            "/search",
            payload.query,
            payload.mode.value,
            resp.results[0].chunk_id if resp.results else None,
            resp.timings.total_ms,
            True,
        )
        return resp

    resp = _get_pipeline(request).search(payload)
    cache.set(cache_key, resp)
    history.record(
        "/search",
        payload.query,
        payload.mode.value,
        resp.results[0].chunk_id if resp.results else None,
        resp.timings.total_ms,
        False,
    )
    return resp


@router.post("/compare", response_model=CompareResponse, tags=["retrieval"])
def compare_before_after(payload: SearchRequest, request: Request) -> CompareResponse:
    """Compare Hybrid RRF rankings before and after Cross-Encoder reranking."""
    cache = request.app.state.query_cache
    history = request.app.state.query_history
    metrics = request.app.state.metrics

    metrics.observe_retrieval("compare")
    cache_key = cache.make_key("compare", payload.model_dump(mode="json"))
    cached = cache.get(cache_key)
    if cached is not None:
        resp = cached.model_copy(update={"cache_hit": True})
        history.record(
            "/compare",
            payload.query,
            payload.fusion.value,
            resp.after_rerank[0].chunk_id if resp.after_rerank else None,
            resp.timings.total_ms,
            True,
        )
        return resp

    resp = _get_pipeline(request).compare(payload)
    cache.set(cache_key, resp)
    history.record(
        "/compare",
        payload.query,
        payload.fusion.value,
        resp.after_rerank[0].chunk_id if resp.after_rerank else None,
        resp.timings.total_ms,
        False,
    )
    return resp


@router.post("/rag/answer", response_model=RagAnswerResponse, tags=["rag"])
def rag_answer(payload: RagAnswerRequest, request: Request) -> RagAnswerResponse:
    """Retrieve context and synthesize a citation-grounded answer."""
    metrics = request.app.state.metrics
    metrics.observe_retrieval(f"rag:{payload.mode.value}")
    return _get_pipeline(request).answer(
        query=payload.query,
        top_k=payload.top_k,
        mode=payload.mode,
        deduplicate=payload.deduplicate,
        expand_neighbors=payload.expand_neighbors,
        filters=payload.filters,
    )


@router.get("/history", tags=["observability"])
def get_query_history(request: Request, limit: int = Query(default=25, ge=1, le=50)) -> list[dict[str, Any]]:
    """Return recent search/compare query execution history."""
    return request.app.state.query_history.list_items(limit=limit)


@router.delete("/history", dependencies=[Depends(verify_api_token)], tags=["observability"])
def clear_query_history(request: Request) -> dict[str, str]:
    """Clear recorded query history."""
    request.app.state.query_history.clear()
    return {"status": "cleared"}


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


@router.post(
    "/benchmarks/run",
    dependencies=[Depends(verify_api_token)],
    tags=["evaluation"],
)
def trigger_benchmark(
    request: Request,
    candidate_k: int = Query(default=25, ge=5, le=100),
) -> dict[str, Any]:
    """Run the reproducible benchmark suite live and update published reports."""
    from rag.eval.run_benchmark import run_benchmark

    pipeline = _get_pipeline(request)
    report = run_benchmark(
        corpus_dir=Path("data/corpus"),
        eval_path=Path("data/eval/golden_queries.json"),
        results_out=pipeline.settings.benchmark_results_path,
        report_out=pipeline.settings.benchmark_report_path,
        settings=pipeline.settings,
        candidate_k=candidate_k,
    )
    _invalidate_cache(request)
    return report
