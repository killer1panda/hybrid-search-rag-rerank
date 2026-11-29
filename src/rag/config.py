"""Configuration settings for the Hybrid Search RAG system."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Hybrid Search RAG with Reranking"
    app_version: str = "0.2.0"

    # Storage & vector backend
    vector_backend: Literal["chroma", "pgvector"] = "chroma"
    chroma_persist_dir: Path = Path("storage/chroma")
    bm25_index_path: Path = Path("storage/bm25_index.pkl")
    collection_name: str = "engineering_kb"
    database_url: str = "postgresql://rag:rag@localhost:5432/rag_db"
    pgvector_ef_search: int = Field(default=100, ge=10, le=1000)
    pgvector_iterative_scan: bool = True

    # Embedding & cross-encoder models
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    embedding_dim: int = 384

    # Chunking defaults
    chunk_size: int = Field(default=650, ge=150, le=4000)
    chunk_overlap: int = Field(default=90, ge=0, le=1000)

    # BM25 tuning
    bm25_k1: float = Field(default=1.5, ge=0.1, le=5.0)
    bm25_b: float = Field(default=0.75, ge=0.0, le=1.0)
    bm25_title_boost: int = Field(default=2, ge=1, le=5)
    bm25_section_boost: int = Field(default=2, ge=1, le=5)

    # Retrieval, fusion & context assembly defaults
    rrf_k: int = Field(default=60, ge=1, le=500)
    dense_weight: float = Field(default=0.55, ge=0.0, le=1.0)
    bm25_weight: float = Field(default=0.45, ge=0.0, le=1.0)
    candidate_top_k: int = Field(default=25, ge=1, le=200)
    final_top_k: int = Field(default=5, ge=1, le=50)
    dedup_threshold: float = Field(default=0.78, ge=0.3, le=1.0)
    max_chunks_per_doc: int = Field(default=3, ge=1, le=20)
    max_context_chars: int = Field(default=8000, ge=500, le=32000)
    rerank_abstention_threshold: float = Field(default=-6.0, ge=-15.0, le=5.0)

    # Optional LLM generation
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"

    # API security, caching & observability
    cors_origins: str = "*"
    api_auth_token: str = ""
    rate_limit_rpm: int = Field(default=120, ge=0, le=10000)
    cache_ttl_seconds: int = Field(default=120, ge=0, le=3600)
    cache_max_entries: int = Field(default=256, ge=16, le=4096)
    pii_redact_logs: bool = True

    # Benchmark artifacts
    benchmark_results_path: Path = Path("benchmarks/results.json")
    benchmark_report_path: Path = Path("benchmarks/BENCHMARK_REPORT.md")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
