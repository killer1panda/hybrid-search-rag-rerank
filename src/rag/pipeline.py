"""Core Hybrid Search RAG pipeline orchestrating ingestion, fusion, reranking, and QA."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from rag.bm25_index import BM25Index
from rag.chunking import chunk_document, load_markdown_corpus, slugify
from rag.config import Settings, get_settings
from rag.embeddings import Embedder, SentenceTransformerEmbedder
from rag.fusion import FusedCandidate, fuse_results
from rag.generator import GroundedAnswerGenerator, build_citations
from rag.models import (
    CompareResponse,
    DocumentChunk,
    DocumentInput,
    IngestResponse,
    RagAnswerResponse,
    RetrievalMode,
    ScoredChunk,
    SearchRequest,
    SearchResponse,
    StageTimings,
)
from rag.reranker import CrossEncoderReranker, Reranker, _to_scored_chunk
from rag.vector_store import ChromaVectorStore, PgVectorStore, VectorStore


def create_vector_store(settings: Settings) -> VectorStore:
    """Instantiate configured vector store backend."""
    if settings.vector_backend == "pgvector":
        return PgVectorStore(
            database_url=settings.database_url,
            embedding_dim=settings.embedding_dim,
        )
    return ChromaVectorStore(
        persist_dir=settings.chroma_persist_dir,
        collection_name=settings.collection_name,
    )


class HybridRAGPipeline:
    """End-to-end Hybrid Search (BM25 + Dense) + Cross-Encoder Reranking pipeline."""

    def __init__(
        self,
        settings: Settings | None = None,
        embedder: Embedder | None = None,
        vector_store: VectorStore | None = None,
        bm25_index: BM25Index | None = None,
        reranker: Reranker | None = None,
        generator: GroundedAnswerGenerator | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedder: Embedder = embedder or SentenceTransformerEmbedder(
            model_name=self.settings.embedding_model,
            dimension=self.settings.embedding_dim,
        )
        self.vector_store: VectorStore = vector_store or create_vector_store(self.settings)
        self.bm25_index: BM25Index = bm25_index or BM25Index(
            persist_path=self.settings.bm25_index_path
        )
        self.reranker: Reranker = reranker or CrossEncoderReranker(
            model_name=self.settings.cross_encoder_model
        )
        self.generator: GroundedAnswerGenerator = generator or GroundedAnswerGenerator(
            api_key=self.settings.openai_api_key,
            base_url=self.settings.openai_base_url,
            model=self.settings.llm_model,
        )

    def ingest_documents(
        self,
        documents: list[DocumentInput],
        replace_existing: bool = True,
    ) -> IngestResponse:
        """Chunk, embed, and index documents into both BM25 and the vector store."""
        t0 = time.perf_counter()
        resolved_ids = [doc.doc_id or slugify(doc.title) for doc in documents]

        if replace_existing and resolved_ids:
            self.bm25_index.delete_by_doc_ids(resolved_ids)
            self.vector_store.delete_by_doc_ids(resolved_ids)

        all_chunks: list[DocumentChunk] = []
        for doc in documents:
            all_chunks.extend(
                chunk_document(
                    doc,
                    chunk_size=self.settings.chunk_size,
                    chunk_overlap=self.settings.chunk_overlap,
                )
            )

        if all_chunks:
            texts = [
                f"{c.title} — {c.section}\n{c.content}" if c.section else f"{c.title}\n{c.content}"
                for c in all_chunks
            ]
            embeddings = self.embedder.embed_documents(texts)
            self.vector_store.upsert(all_chunks, embeddings)
            self.bm25_index.upsert(all_chunks)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return IngestResponse(
            documents_processed=len(documents),
            chunks_indexed=len(all_chunks),
            doc_ids=resolved_ids,
            elapsed_ms=elapsed_ms,
        )

    def ingest_directory(self, corpus_dir: Path, clear_first: bool = False) -> IngestResponse:
        """Load and ingest all markdown files in a corpus directory."""
        if clear_first:
            self.clear()
        docs = load_markdown_corpus(corpus_dir)
        return self.ingest_documents(docs, replace_existing=not clear_first)

    def clear(self) -> None:
        """Clear both sparse and dense indexes."""
        self.bm25_index.clear()
        self.vector_store.clear()

    def stats(self) -> dict[str, Any]:
        """Return index counts and runtime configuration."""
        return {
            "vector_backend": self.settings.vector_backend,
            "indexed_chunks": len(self.bm25_index),
            "vector_chunks": self.vector_store.count(),
            "indexed_documents": self.bm25_index.document_count,
            "embedding_model": self.settings.embedding_model,
            "cross_encoder_model": self.settings.cross_encoder_model,
        }

    def list_documents(self) -> list[dict[str, Any]]:
        """List currently indexed documents."""
        return self.bm25_index.list_documents()

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        """Return metadata and ordered chunks for a single indexed document."""
        chunks = self.bm25_index.get_document_chunks(doc_id)
        if not chunks:
            return None
        first = chunks[0]
        return {
            "doc_id": first.doc_id,
            "title": first.title,
            "category": first.metadata.get("category", "general"),
            "source": first.metadata.get("source", "manual"),
            "chunk_count": len(chunks),
            "chunks": [c.model_dump() for c in chunks],
        }

    def _run_retrievers(
        self,
        request: SearchRequest,
    ) -> tuple[
        list[tuple[DocumentChunk, float]],
        list[tuple[DocumentChunk, float]],
        float,
        float,
    ]:
        bm25_results: list[tuple[DocumentChunk, float]] = []
        dense_results: list[tuple[DocumentChunk, float]] = []
        bm25_ms = 0.0
        dense_ms = 0.0

        fetch_k = max(request.top_k, request.candidate_k)

        if request.mode in (RetrievalMode.BM25, RetrievalMode.HYBRID, RetrievalMode.HYBRID_RERANK):
            t_b = time.perf_counter()
            bm25_results = self.bm25_index.search(
                query=request.query,
                top_k=fetch_k,
                filters=request.filters,
            )
            bm25_ms = round((time.perf_counter() - t_b) * 1000.0, 2)

        if request.mode in (RetrievalMode.DENSE, RetrievalMode.HYBRID, RetrievalMode.HYBRID_RERANK):
            t_d = time.perf_counter()
            query_vec = self.embedder.embed_query(request.query)
            dense_results = self.vector_store.search(
                query_embedding=query_vec,
                top_k=fetch_k,
                filters=request.filters,
            )
            dense_ms = round((time.perf_counter() - t_d) * 1000.0, 2)

        return bm25_results, dense_results, bm25_ms, dense_ms

    def search(self, request: SearchRequest) -> SearchResponse:
        """Execute search in the requested retrieval mode."""
        t_total = time.perf_counter()
        bm25_results, dense_results, bm25_ms, dense_ms = self._run_retrievers(request)

        fusion_ms = 0.0
        rerank_ms = 0.0
        results: list[ScoredChunk] = []
        total_candidates = 0

        if request.mode == RetrievalMode.BM25:
            total_candidates = len(bm25_results)
            for idx, (chunk, score) in enumerate(bm25_results[: request.top_k], start=1):
                cand = FusedCandidate(
                    chunk=chunk,
                    fusion_score=score,
                    fusion_rank=idx,
                    bm25_rank=idx,
                    bm25_score=score,
                )
                results.append(_to_scored_chunk(cand, final_rank=idx, score=score))

        elif request.mode == RetrievalMode.DENSE:
            total_candidates = len(dense_results)
            for idx, (chunk, score) in enumerate(dense_results[: request.top_k], start=1):
                cand = FusedCandidate(
                    chunk=chunk,
                    fusion_score=score,
                    fusion_rank=idx,
                    dense_rank=idx,
                    dense_score=score,
                )
                results.append(_to_scored_chunk(cand, final_rank=idx, score=score))

        else:
            t_f = time.perf_counter()
            fused = fuse_results(
                bm25_results=bm25_results,
                dense_results=dense_results,
                method=request.fusion,
                rrf_k=request.rrf_k,
                bm25_weight=request.bm25_weight,
                dense_weight=request.dense_weight,
                top_k=max(request.top_k, request.candidate_k),
            )
            fusion_ms = round((time.perf_counter() - t_f) * 1000.0, 2)
            total_candidates = len(fused)

            if request.mode == RetrievalMode.HYBRID:
                results = [
                    _to_scored_chunk(cand, final_rank=idx, score=cand.fusion_score)
                    for idx, cand in enumerate(fused[: request.top_k], start=1)
                ]
            else:
                t_r = time.perf_counter()
                results = self.reranker.rerank(
                    query=request.query,
                    candidates=fused,
                    top_k=request.top_k,
                )
                rerank_ms = round((time.perf_counter() - t_r) * 1000.0, 2)

        total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)
        return SearchResponse(
            query=request.query,
            mode=request.mode,
            fusion=request.fusion,
            total_candidates_considered=total_candidates,
            results=results,
            timings=StageTimings(
                bm25_ms=bm25_ms,
                dense_ms=dense_ms,
                fusion_ms=fusion_ms,
                rerank_ms=rerank_ms,
                total_ms=total_ms,
            ),
        )

    def compare(self, request: SearchRequest) -> CompareResponse:
        """Run Hybrid Search and return side-by-side before/after Cross-Encoder rankings."""
        t_total = time.perf_counter()
        bm25_results, dense_results, bm25_ms, dense_ms = self._run_retrievers(request)

        t_f = time.perf_counter()
        fused = fuse_results(
            bm25_results=bm25_results,
            dense_results=dense_results,
            method=request.fusion,
            rrf_k=request.rrf_k,
            bm25_weight=request.bm25_weight,
            dense_weight=request.dense_weight,
            top_k=max(request.top_k, request.candidate_k),
        )
        fusion_ms = round((time.perf_counter() - t_f) * 1000.0, 2)

        before = [
            _to_scored_chunk(cand, final_rank=idx, score=cand.fusion_score)
            for idx, cand in enumerate(fused[: request.top_k], start=1)
        ]

        t_r = time.perf_counter()
        after = self.reranker.rerank(
            query=request.query,
            candidates=fused,
            top_k=request.top_k,
        )
        rerank_ms = round((time.perf_counter() - t_r) * 1000.0, 2)

        promoted = [c.chunk_id for c in after if (c.rank_delta or 0) > 0]
        total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)

        return CompareResponse(
            query=request.query,
            before_rerank=before,
            after_rerank=after,
            promoted_chunks=promoted,
            timings=StageTimings(
                bm25_ms=bm25_ms,
                dense_ms=dense_ms,
                fusion_ms=fusion_ms,
                rerank_ms=rerank_ms,
                total_ms=total_ms,
            ),
        )

    def answer(
        self,
        query: str,
        top_k: int = 4,
        mode: RetrievalMode = RetrievalMode.HYBRID_RERANK,
        filters: dict[str, Any] | None = None,
    ) -> RagAnswerResponse:
        """Retrieve relevant context and generate a grounded answer with citations."""
        search_resp = self.search(
            SearchRequest(
                query=query,
                mode=mode,
                top_k=top_k,
                candidate_k=max(self.settings.candidate_top_k, top_k * 4),
                filters=filters,
            )
        )
        t_gen = time.perf_counter()
        answer_text, backend_label = self.generator.generate(query, search_resp.results)
        gen_ms = round((time.perf_counter() - t_gen) * 1000.0, 2)

        timings = search_resp.timings.model_copy(
            update={
                "generation_ms": gen_ms,
                "total_ms": round(search_resp.timings.total_ms + gen_ms, 2),
            }
        )
        return RagAnswerResponse(
            query=query,
            answer=answer_text,
            generator_backend=backend_label,
            citations=build_citations(search_resp.results),
            retrieved_chunks=search_resp.results,
            timings=timings,
        )
