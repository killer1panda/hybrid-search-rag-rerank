"""FastAPI application factory with middleware, caching, metrics, and static SaaS UI."""

from __future__ import annotations

import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from rag.api.cache import MetricsRegistry, QueryHistoryBuffer, QueryLRUCache
from rag.api.routes import router
from rag.api.security import SlidingWindowRateLimiter, redact_pii
from rag.config import Settings, get_settings
from rag.pipeline import HybridRAGPipeline

_STATIC_DIR = Path(__file__).parent / "static"
logger = logging.getLogger("rag.api")


def create_app(
    pipeline: HybridRAGPipeline | None = None,
    settings: Settings | None = None,
    auto_ingest_sample: bool = True,
    warmup_models: bool = False,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = settings or (pipeline.settings if pipeline else get_settings())

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        active_pipeline = pipeline or HybridRAGPipeline(settings=cfg)
        if auto_ingest_sample and len(active_pipeline.bm25_index) == 0:
            corpus_dir = Path("data/corpus")
            if corpus_dir.exists():
                active_pipeline.ingest_directory(corpus_dir, clear_first=False)
        if warmup_models:
            active_pipeline.embedder.embed_query("warmup")
            if hasattr(active_pipeline.reranker, "_get_model"):
                active_pipeline.reranker._get_model()

        app.state.pipeline = active_pipeline
        app.state.query_cache = QueryLRUCache(
            max_entries=cfg.cache_max_entries,
            ttl_seconds=cfg.cache_ttl_seconds,
        )
        app.state.query_history = QueryHistoryBuffer(max_items=50)
        app.state.metrics = MetricsRegistry()
        app.state.rate_limiter = SlidingWindowRateLimiter(requests_per_minute=cfg.rate_limit_rpm)
        yield
        logger.info("Shutting down %s cleanly.", cfg.app_name)

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description=(
            "Two-stage Hybrid Search RAG combining BM25 + Chroma/pgvector + Reciprocal Rank Fusion "
            "with Cross-Encoder reranking and reproducible Recall@K / MRR benchmarks."
        ),
        lifespan=lifespan,
    )

    allowed_origins = [o.strip() for o in cfg.cors_origins.split(",") if o.strip()] or ["*"]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(GZipMiddleware, minimum_size=1024)

    @app.middleware("http")
    async def observability_and_guard_middleware(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        client_ip = request.client.host if request.client else "unknown"

        limiter: SlidingWindowRateLimiter | None = getattr(request.app.state, "rate_limiter", None)
        if limiter is not None and not request.url.path.startswith("/assets"):
            allowed, retry_after = limiter.check(client_ip)
            if not allowed:
                return JSONResponse(
                    status_code=429,
                    content={"detail": "Rate limit exceeded.", "request_id": request_id},
                    headers={"Retry-After": str(retry_after), "X-Request-ID": request_id},
                )

        t0 = time.perf_counter()
        response = await call_next(request)
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-Ms"] = str(duration_ms)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        if request.url.path.startswith("/assets/"):
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"

        metrics: MetricsRegistry | None = getattr(request.app.state, "metrics", None)
        if metrics is not None:
            metrics.observe_http(request.method, request.url.path, response.status_code, duration_ms)

        if logger.isEnabledFor(logging.INFO):
            log_payload = {
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "duration_ms": duration_ms,
            }
            msg = json.dumps(log_payload)
            logger.info(redact_pii(msg) if cfg.pii_redact_logs else msg)

        return response

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException):
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail, "path": request.url.path},
        )

    @app.exception_handler(ValueError)
    async def value_error_handler(request: Request, exc: ValueError):
        return JSONResponse(
            status_code=400,
            content={"detail": str(exc), "path": request.url.path},
        )

    app.include_router(router)

    assets_dir = _STATIC_DIR / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app.get("/", include_in_schema=False)
    def serve_dashboard() -> FileResponse:
        return FileResponse(_STATIC_DIR / "index.html")

    return app


app = create_app(warmup_models=True)
