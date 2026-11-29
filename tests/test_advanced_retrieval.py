"""Unit tests for code-fence chunking, incremental skip, context assembly, and PgVector SQL."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from rag.bm25_index import BM25Index
from rag.chunking import chunk_document
from rag.config import Settings
from rag.embeddings import HashEmbedder
from rag.generator import (
    GroundedAnswerGenerator,
    assemble_context,
    format_xml_context,
    verify_citations,
)
from rag.models import DocumentChunk, DocumentInput, ScoredChunk
from rag.pipeline import HybridRAGPipeline
from rag.reranker import LexicalOverlapReranker, sigmoid_probability
from rag.vector_store import ChromaVectorStore, PgVectorStore


def test_chunk_document_preserves_fenced_code_blocks() -> None:
    code_block = "```sql\nSET LOCAL hnsw.ef_search = 100;\nSELECT * FROM document_chunks;\n```"
    doc = DocumentInput(
        doc_id="sql-guide",
        title="SQL Guide",
        content=f"## Tuning\nIntro text.\n\n{code_block}\n\nClosing explanation sentence.",
    )
    chunks = chunk_document(doc, chunk_size=140, chunk_overlap=20)
    assert any(code_block in c.content for c in chunks)


def test_bm25_list_filter_and_phrase_boost(tmp_path: Path) -> None:
    idx = BM25Index(persist_path=tmp_path / "bm25.pkl", k1=1.4, b=0.7)
    idx.upsert(
        [
            DocumentChunk(
                chunk_id="a::chunk_000",
                doc_id="a",
                title="Pgvector",
                section="Tuning",
                content='Run "SET LOCAL hnsw.ef_search = 100" inside transactions.',
                chunk_index=0,
                metadata={"category": "databases"},
            ),
            DocumentChunk(
                chunk_id="b::chunk_000",
                doc_id="b",
                title="Redis",
                section="Eviction",
                content="Use volatile-lru policy inside memory constrained clusters.",
                chunk_index=0,
                metadata={"category": "architecture"},
            ),
        ]
    )
    hits = idx.search('"hnsw.ef_search = 100"', filters={"category": ["databases", "security"]})
    assert len(hits) == 1
    assert hits[0][0].chunk_id == "a::chunk_000"
    assert idx.get_stats()["vocab_size"] > 5


def test_incremental_skip_unchanged_and_delete_document(tmp_path: Path) -> None:
    settings = Settings(
        chroma_persist_dir=tmp_path / "chroma",
        bm25_index_path=tmp_path / "bm25.pkl",
        collection_name="inc_test",
    )
    pipeline = HybridRAGPipeline(
        settings=settings,
        embedder=HashEmbedder(dimension=384),
        vector_store=ChromaVectorStore(settings.chroma_persist_dir, settings.collection_name),
        bm25_index=BM25Index(persist_path=settings.bm25_index_path),
        reranker=LexicalOverlapReranker(),
    )
    doc = DocumentInput(doc_id="doc1", title="Doc One", content="## S1\nContent A.")
    first = pipeline.ingest_documents([doc], skip_unchanged=True)
    assert first.documents_processed == 1
    assert first.documents_skipped == 0

    second = pipeline.ingest_documents([doc], skip_unchanged=True)
    assert second.documents_processed == 0
    assert second.documents_skipped == 1

    deleted = pipeline.delete_document("doc1")
    assert deleted is not None
    assert deleted.chunks_removed == 1
    assert pipeline.stats()["indexed_chunks"] == 0


def test_dimension_mismatch_raises_err_pgvec_409(tmp_path: Path) -> None:
    store = ChromaVectorStore(tmp_path / "chroma", "dim_test", embedding_dim=384)
    chunk = DocumentChunk(
        chunk_id="d::chunk_000",
        doc_id="d",
        title="T",
        content="Body",
        chunk_index=0,
    )
    with pytest.raises(ValueError, match="ERR_PGVEC_409"):
        store.upsert([chunk], [[0.1, 0.2, 0.3]])


def test_context_assembly_dedup_xml_and_abstention() -> None:
    c1 = ScoredChunk(
        chunk_id="d1::0",
        doc_id="d1",
        title="Guide",
        section="S1",
        content="Configure hnsw.ef_search to 100 inside transactions for higher recall.",
        score=2.0,
        rank=1,
        rerank_score=2.0,
    )
    c2_dup = ScoredChunk(
        chunk_id="d1::1",
        doc_id="d1",
        title="Guide",
        section="S2",
        content="Configure hnsw.ef_search to 100 inside transactions for higher recall!",
        score=1.8,
        rank=2,
        rerank_score=1.8,
    )
    assembled = assemble_context([c1, c2_dup], deduplicate=True, dedup_threshold=0.75)
    assert len(assembled) == 1

    xml = format_xml_context(assembled)
    assert '<passage id="1"' in xml[0]
    assert verify_citations("See [1] and invalid [9].", num_passages=1) == [1]
    assert sigmoid_probability(0.0) == pytest.approx(0.5)

    gen = GroundedAnswerGenerator(abstention_threshold=-2.0)
    low_chunk = c1.model_copy(update={"rerank_score": -5.5})
    ans, backend, abstained, _, _ = gen.generate("anything", [low_chunk])
    assert abstained is True
    assert backend == "abstention-gate"
    assert "Low retrieval confidence" in ans


def test_pgvector_filter_sql_and_mocked_upsert(monkeypatch: pytest.MonkeyPatch) -> None:
    store = PgVectorStore.__new__(PgVectorStore)
    store.embedding_dim = 384
    store.ef_search = 100
    store.iterative_scan = True
    store.batch_size = 250

    where_sql, params = store._build_filter_sql({"category": ["databases", "security"]})
    assert "metadata->>%s = ANY(%s)" in where_sql
    assert params == ["category", ["databases", "security"]]

    mock_cur = MagicMock()
    mock_conn = MagicMock()
    mock_conn.__enter__.return_value = mock_conn
    mock_conn.cursor.return_value.__enter__.return_value = mock_cur
    monkeypatch.setattr(store, "_connect", lambda autocommit=True: mock_conn)

    chunk = DocumentChunk(
        chunk_id="p::0",
        doc_id="p",
        title="Pg",
        section="HNSW",
        content="Test",
        chunk_index=0,
        metadata={"category": "databases"},
    )
    store.upsert([chunk], [[0.0] * 384])
    assert mock_cur.executemany.called
