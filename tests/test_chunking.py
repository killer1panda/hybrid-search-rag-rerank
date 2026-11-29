"""Unit tests for header-aware markdown chunking and corpus loading."""

from pathlib import Path

from rag.chunking import chunk_document, load_markdown_corpus, slugify
from rag.models import DocumentInput


def test_slugify_normalizes_text() -> None:
    assert slugify("PostgreSQL pgvector Guide!") == "postgresql-pgvector-guide"
    assert slugify("---") == "document"


def test_chunk_document_preserves_header_hierarchy() -> None:
    doc = DocumentInput(
        doc_id="test-doc",
        title="Test Guide",
        category="databases",
        content=(
            "# Intro\nOverview paragraph.\n\n"
            "## HNSW\nBuild parameters.\n\n"
            "### Query Tuning\nSet ef_search to 100."
        ),
    )
    chunks = chunk_document(doc, chunk_size=500, chunk_overlap=50)
    assert len(chunks) == 3
    assert [c.chunk_id for c in chunks] == [
        "test-doc::chunk_000",
        "test-doc::chunk_001",
        "test-doc::chunk_002",
    ]
    assert chunks[0].section == "Intro"
    assert chunks[1].section == "Intro > HNSW"
    assert chunks[2].section == "Intro > HNSW > Query Tuning"
    assert chunks[2].metadata["category"] == "databases"


def test_recursive_split_respects_chunk_size() -> None:
    sentences = " ".join(f"Sentence number {i} contains specific engineering facts." for i in range(40))
    doc = DocumentInput(doc_id="long-doc", title="Long", content=f"## Section\n{sentences}")
    chunks = chunk_document(doc, chunk_size=240, chunk_overlap=40)
    assert len(chunks) > 3
    assert all(len(c.content) <= 240 for c in chunks)


def test_load_markdown_corpus_reads_built_in_docs() -> None:
    docs = load_markdown_corpus(Path("data/corpus"))
    assert len(docs) == 24
    ids = {d.doc_id for d in docs}
    assert "pgvector-indexing" in ids
    assert "hybrid-search-fusion" in ids
