"""End-to-end pipeline tests using isolated Chroma storage and deterministic test doubles."""

from pathlib import Path

from rag.bm25_index import BM25Index
from rag.config import Settings
from rag.embeddings import HashEmbedder
from rag.models import DocumentInput, RetrievalMode, SearchRequest
from rag.pipeline import HybridRAGPipeline
from rag.reranker import LexicalOverlapReranker
from rag.vector_store import ChromaVectorStore


def _build_test_pipeline(tmp_path: Path) -> HybridRAGPipeline:
    settings = Settings(
        chroma_persist_dir=tmp_path / "chroma",
        bm25_index_path=tmp_path / "bm25.pkl",
        collection_name="test_kb",
        openai_api_key="",
    )
    return HybridRAGPipeline(
        settings=settings,
        embedder=HashEmbedder(dimension=384),
        vector_store=ChromaVectorStore(
            persist_dir=settings.chroma_persist_dir,
            collection_name=settings.collection_name,
        ),
        bm25_index=BM25Index(persist_path=settings.bm25_index_path),
        reranker=LexicalOverlapReranker(),
    )


def test_ingest_search_compare_and_answer_flow(tmp_path: Path) -> None:
    pipeline = _build_test_pipeline(tmp_path)
    docs = [
        DocumentInput(
            doc_id="pgvec",
            title="pgvector Guide",
            category="databases",
            content=(
                "## Build Options\nSet m and ef_construction when creating the HNSW index.\n\n"
                "## Runtime Recall\nSet SET LOCAL hnsw.ef_search = 100 inside a transaction."
            ),
        ),
        DocumentInput(
            doc_id="redis",
            title="Redis Caching",
            category="architecture",
            content="## Eviction\nUse volatile-lru when mixing durable keys and TTL caches.",
        ),
    ]

    ingest = pipeline.ingest_documents(docs)
    assert ingest.documents_processed == 2
    assert ingest.chunks_indexed == 3

    cmp = pipeline.compare(
        SearchRequest(
            query="How do I set hnsw.ef_search inside a transaction?",
            top_k=3,
            candidate_k=5,
        )
    )
    assert len(cmp.after_rerank) >= 1
    assert cmp.after_rerank[0].chunk_id == "pgvec::chunk_001"

    rag = pipeline.answer(
        query="What eviction policy mixes durable keys and TTL caches?",
        top_k=2,
        mode=RetrievalMode.HYBRID_RERANK,
        filters={"category": "architecture"},
    )
    assert "[1]" in rag.answer
    assert rag.citations[0].doc_id == "redis"
    assert rag.generator_backend == "extractive-local"
