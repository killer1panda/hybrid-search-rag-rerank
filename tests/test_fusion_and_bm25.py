"""Unit tests for BM25 tokenization, persistence, and hybrid rank fusion."""

from pathlib import Path

from rag.bm25_index import BM25Index, tokenize
from rag.fusion import fuse_results
from rag.models import DocumentChunk, FusionMethod


def test_tokenize_preserves_compound_symbols_and_subtokens() -> None:
    tokens = tokenize("Set hnsw.ef_search after ERR_PGVEC_409")
    assert "hnsw.ef_search" in tokens
    assert "hnsw" in tokens
    assert "ef" in tokens
    assert "search" in tokens
    assert "err_pgvec_409" in tokens
    assert "pgvec" in tokens


def test_bm25_persistence_and_metadata_filtering(tmp_path: Path) -> None:
    index_path = tmp_path / "bm25.pkl"
    c1 = DocumentChunk(
        chunk_id="d1::chunk_000",
        doc_id="d1",
        title="Postgres",
        section="HNSW",
        content="Tune hnsw.ef_search inside a transaction.",
        chunk_index=0,
        metadata={"category": "databases"},
    )
    c2 = DocumentChunk(
        chunk_id="d2::chunk_000",
        doc_id="d2",
        title="Redis",
        section="LRU",
        content="Configure volatile-lru for cache eviction.",
        chunk_index=0,
        metadata={"category": "architecture"},
    )

    idx = BM25Index(persist_path=index_path)
    idx.upsert([c1, c2])
    assert len(idx) == 2

    reloaded = BM25Index(persist_path=index_path)
    hits = reloaded.search("hnsw.ef_search", top_k=5, filters={"category": "databases"})
    assert len(hits) == 1
    assert hits[0][0].chunk_id == "d1::chunk_000"

    filtered_out = reloaded.search("hnsw.ef_search", top_k=5, filters={"category": "architecture"})
    assert filtered_out == []


def test_rrf_prioritizes_consensus_candidates() -> None:
    def mk(cid: str) -> DocumentChunk:
        return DocumentChunk(
            chunk_id=cid,
            doc_id="doc",
            title="Doc",
            section="Sec",
            content="Body",
            chunk_index=0,
        )

    bm25 = [(mk("c_both"), 8.0), (mk("c_bm25_only"), 7.5)]
    dense = [(mk("c_dense_only"), 0.91), (mk("c_both"), 0.85)]

    fused = fuse_results(bm25, dense, method=FusionMethod.RRF, rrf_k=60, top_k=3)
    assert fused[0].chunk.chunk_id == "c_both"
    assert fused[0].bm25_rank == 1
    assert fused[0].dense_rank == 2


def test_weighted_fusion_uses_normalized_scores() -> None:
    def mk(cid: str) -> DocumentChunk:
        return DocumentChunk(
            chunk_id=cid,
            doc_id="doc",
            title="Doc",
            section="Sec",
            content="Body",
            chunk_index=0,
        )

    bm25 = [(mk("a"), 10.0), (mk("b"), 1.0)]
    dense = [(mk("b"), 0.99), (mk("a"), 0.20)]

    fused = fuse_results(
        bm25,
        dense,
        method=FusionMethod.WEIGHTED,
        bm25_weight=0.2,
        dense_weight=0.8,
        top_k=2,
    )
    assert fused[0].chunk.chunk_id == "b"
