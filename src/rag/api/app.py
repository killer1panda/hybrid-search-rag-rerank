"""FastAPI application factory with lifespan initialization and static UI."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from rag.api.routes import router
from rag.config import Settings, get_settings
from rag.pipeline import HybridRAGPipeline

_STATIC_DIR = Path(__file__).parent / "static"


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
        yield

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description=(
            "Two-stage Hybrid Search RAG combining BM25 + Chroma/pgvector + Reciprocal Rank Fusion "
            "with Cross-Encoder reranking and reproducible Recall@K / MRR benchmarks."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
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
