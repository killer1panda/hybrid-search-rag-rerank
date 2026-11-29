"""Core Hybrid Search RAG pipeline orchestrating ingestion, fusion, reranking, and QA."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from rag.bm25_index import BM25Index
from rag.chunking import chunk_document, compute_content_hash, load_corpus_directory, slugify
from rag.config import Settings, get_settings
from rag.embeddings import Embedder, SentenceTransformerEmbedder
from rag.fusion import FusedCandidate, fuse_results
from rag.generator import GroundedAnswerGenerator, assemble_context, build_citations
from rag.models import (
    CompareResponse,
    DeleteDocumentResponse,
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
            ef_search=settings.pgvector_ef_search,
            iterative_scan=settings.pgvector_iterative_scan,
        )
    return ChromaVectorStore(
        persist_dir=settings.chroma_persist_dir,
        collection_name=settings.collection_name,
        embedding_dim=settings.embedding_dim,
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
            persist_path=self.settings.bm25_index_path,
            k1=self.settings.bm25_k1,
            b=self.settings.bm25_b,
            title_boost=self.settings.bm25_title_boost,
            section_boost=self.settings.bm25_section_boost,
        )
        self.reranker: Reranker = reranker or CrossEncoderReranker(
            model_name=self.settings.cross_encoder_model
        )
        self.generator: GroundedAnswerGenerator = generator or GroundedAnswerGenerator(
            api_key=self.settings.openai_api_key,
            base_url=self.settings.openai_base_url,
            model=self.settings.llm_model,
            abstention_threshold=self.settings.rerank_abstention_threshold,
        )

    def ingest_documents(
        self,
        documents: list[DocumentInput],
        replace_existing: bool = True,
        skip_unchanged: bool = True,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> IngestResponse:
        """Chunk, embed in batches, and index documents into both BM25 and the vector store."""
        t0 = time.perf_counter()
        existing_hashes = self.bm25_index.get_doc_hashes() if skip_unchanged else {}
        resolved_ids: list[str] = []
        docs_to_index: list[DocumentInput] = []
        skipped = 0

        for doc in documents:
            doc_id = doc.doc_id or slugify(doc.title)
            resolved_ids.append(doc_id)
            doc_hash = compute_content_hash(doc)
            if skip_unchanged and existing_hashes.get(doc_id) == doc_hash:
                skipped += 1
                continue
            docs_to_index.append(doc.model_copy(update={"doc_id": doc_id}))

        ids_to_replace = [d.doc_id for d in docs_to_index if d.doc_id]
        if replace_existing and ids_to_replace:
            self.bm25_index.delete_by_doc_ids(ids_to_replace)
            self.vector_store.delete_by_doc_ids(ids_to_replace)

        effective_size = chunk_size or self.settings.chunk_size
        effective_overlap = (
            chunk_overlap if chunk_overlap is not None else self.settings.chunk_overlap
        )

        all_chunks: list[DocumentChunk] = []
        for doc in docs_to_index:
            all_chunks.extend(
                chunk_document(
                    doc,
                    chunk_size=effective_size,
                    chunk_overlap=effective_overlap,
                )
            )

        if all_chunks:
            texts = [
                f"{c.title} — {c.section}\n{c.content}" if c.section else f"{c.title}\n{c.content}"
                for c in all_chunks
            ]
            embeddings: list[list[float]] = []
            for start in range(0, len(texts), 32):
                embeddings.extend(self.embedder.embed_documents(texts[start : start + 32]))
            self.vector_store.upsert(all_chunks, embeddings)
            self.bm25_index.upsert(all_chunks)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return IngestResponse(
            documents_processed=len(docs_to_index),
            documents_skipped=skipped,
            chunks_indexed=len(all_chunks),
            doc_ids=resolved_ids,
            elapsed_ms=elapsed_ms,
        )

    def ingest_directory(self, corpus_dir: Path, clear_first: bool = False) -> IngestResponse:
        """Load and ingest all .md/.txt/.json files in a corpus directory."""
        if clear_first:
            self.clear()
        docs = load_corpus_directory(corpus_dir)
        return self.ingest_documents(
            docs,
            replace_existing=not clear_first,
            skip_unchanged=not clear_first,
        )

    def delete_document(self, doc_id: str) -> DeleteDocumentResponse | None:
        """Remove a document and all of its chunks from both BM25 and the vector store."""
        removed = self.bm25_index.delete_by_doc_ids([doc_id])
        if removed == 0:
            return None
        self.vector_store.delete_by_doc_ids([doc_id])
        return DeleteDocumentResponse(doc_id=doc_id, chunks_removed=removed)

    def clear(self) -> None:
        """Clear both sparse and dense indexes."""
        self.bm25_index.clear()
        self.vector_store.clear()

    def stats(self) -> dict[str, Any]:
        """Return index counts, sync status, sparse vocab stats, and runtime configuration."""
        bm25_count = len(self.bm25_index)
        vec_count = self.vector_store.count()
        bm25_stats = self.bm25_index.get_stats()
        return {
            "vector_backend": self.settings.vector_backend,
            "indexed_chunks": bm25_count,
            "vector_chunks": vec_count,
            "indexed_documents": self.bm25_index.document_count,
            "index_in_sync": bm25_count == vec_count,
            "embedding_model": self.settings.embedding_model,
            "cross_encoder_model": self.settings.cross_encoder_model,
            **bm25_stats,
        }

    def list_documents(self) -> list[dict[str, Any]]:
        """List currently indexed documents."""
        return self.bm25_index.list_documents()

    def get_categories(self) -> dict[str, int]:
        """Return category document counts."""
        return self.bm25_index.get_categories()

    def project_corpus_3d(self, query: str | None = None) -> dict[str, Any]:
        """Compute deterministic 3D PCA coordinates for all indexed chunks and an optional query."""
        ids, vectors = self.vector_store.get_all_embeddings()
        if not ids or not vectors:
            return {"points": [], "query_point": None, "explained_variance_ratio": [0.0, 0.0, 0.0]}

        chunk_lookup = {c.chunk_id: c for c in self.bm25_index._chunks}
        matrix = np.asarray(vectors, dtype=np.float64)
        mean_vec = matrix.mean(axis=0)
        centered = matrix - mean_vec

        if centered.shape[0] >= 3:
            _, svals, vt = np.linalg.svd(centered, full_matrices=False)
            components = vt[:3].T
            total_var = float(np.sum(svals**2)) or 1.0
            explained = [
                round(float(svals[i] ** 2 / total_var), 4) if i < len(svals) else 0.0
                for i in range(3)
            ]
        else:
            components = np.eye(centered.shape[1], 3, dtype=np.float64)
            explained = [1.0, 0.0, 0.0]

        coords = centered @ components
        if coords.shape[1] < 3:
            coords = np.pad(coords, ((0, 0), (0, 3 - coords.shape[1])))

        scale = float(np.max(np.abs(coords))) or 1.0
        target_extent = 7.5
        norm_coords = (coords / scale) * target_extent

        points: list[dict[str, Any]] = []
        for idx, cid in enumerate(ids):
            chunk = chunk_lookup.get(cid)
            if chunk is None:
                continue
            points.append(
                {
                    "chunk_id": cid,
                    "doc_id": chunk.doc_id,
                    "title": chunk.title,
                    "section": chunk.section,
                    "category": str(chunk.metadata.get("category", "general")),
                    "x": round(float(norm_coords[idx, 0]), 4),
                    "y": round(float(norm_coords[idx, 1]), 4),
                    "z": round(float(norm_coords[idx, 2]), 4),
                }
            )

        query_point = None
        if query and query.strip():
            q_vec = np.asarray(self.embedder.embed_query(query.strip()), dtype=np.float64)
            q_proj = ((q_vec - mean_vec) @ components) / scale * target_extent
            if len(q_proj) < 3:
                q_proj = np.pad(q_proj, (0, 3 - len(q_proj)))
            query_point = {
                "x": round(float(q_proj[0]), 4),
                "y": round(float(q_proj[1]), 4),
                "z": round(float(q_proj[2]), 4),
            }

        return {
            "points": points,
            "query_point": query_point,
            "explained_variance_ratio": explained,
        }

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

    def _postprocess_results(
        self,
        results: list[ScoredChunk],
        request: SearchRequest,
    ) -> list[ScoredChunk]:
        if request.expand_neighbors and results:
            expanded: list[ScoredChunk] = []
            seen_ids: set[str] = set()
            for item in results:
                if item.chunk_id not in seen_ids:
                    expanded.append(item)
                    seen_ids.add(item.chunk_id)
                chunk_idx = int(item.metadata.get("chunk_index", 0))
                for neighbor in self.bm25_index.get_neighbor_chunks(item.doc_id, chunk_idx, window=1):
                    if neighbor.chunk_id not in seen_ids:
                        seen_ids.add(neighbor.chunk_id)
                        expanded.append(
                            ScoredChunk(
                                chunk_id=neighbor.chunk_id,
                                doc_id=neighbor.doc_id,
                                title=neighbor.title,
                                section=neighbor.section,
                                content=neighbor.content,
                                metadata=neighbor.metadata,
                                score=round(item.score * 0.9, 4),
                                rank=len(expanded) + 1,
                            )
                        )
            results = expanded

        if request.deduplicate or request.max_chunks_per_doc is not None:
            results = assemble_context(
                results,
                deduplicate=request.deduplicate,
                dedup_threshold=self.settings.dedup_threshold,
                max_chunks_per_doc=request.max_chunks_per_doc or self.settings.max_chunks_per_doc,
                max_context_chars=self.settings.max_context_chars * 4,
            )
        return results[: request.top_k]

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
        post_cap = max(request.top_k, request.top_k * 2)

        if request.mode == RetrievalMode.BM25:
            total_candidates = len(bm25_results)
            for idx, (chunk, score) in enumerate(bm25_results[:post_cap], start=1):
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
            for idx, (chunk, score) in enumerate(dense_results[:post_cap], start=1):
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
            rerank_pool = request.rerank_top_n or max(request.top_k, request.candidate_k)
            fused = fuse_results(
                bm25_results=bm25_results,
                dense_results=dense_results,
                method=request.fusion,
                rrf_k=request.rrf_k,
                bm25_weight=request.bm25_weight,
                dense_weight=request.dense_weight,
                top_k=rerank_pool,
            )
            fusion_ms = round((time.perf_counter() - t_f) * 1000.0, 2)
            total_candidates = len(fused)

            if request.mode == RetrievalMode.HYBRID:
                results = [
                    _to_scored_chunk(cand, final_rank=idx, score=cand.fusion_score)
                    for idx, cand in enumerate(fused[:post_cap], start=1)
                ]
            else:
                t_r = time.perf_counter()
                results = self.reranker.rerank(
                    query=request.query,
                    candidates=fused,
                    top_k=post_cap,
                )
                rerank_ms = round((time.perf_counter() - t_r) * 1000.0, 2)

        results = self._postprocess_results(results, request)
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
        rerank_pool = request.rerank_top_n or max(request.top_k, request.candidate_k)
        fused = fuse_results(
            bm25_results=bm25_results,
            dense_results=dense_results,
            method=request.fusion,
            rrf_k=request.rrf_k,
            bm25_weight=request.bm25_weight,
            dense_weight=request.dense_weight,
            top_k=rerank_pool,
        )
        fusion_ms = round((time.perf_counter() - t_f) * 1000.0, 2)

        before_raw = [
            _to_scored_chunk(cand, final_rank=idx, score=cand.fusion_score)
            for idx, cand in enumerate(fused[: max(request.top_k, request.top_k * 2)], start=1)
        ]

        t_r = time.perf_counter()
        after_raw = self.reranker.rerank(
            query=request.query,
            candidates=fused,
            top_k=max(request.top_k, request.top_k * 2),
        )
        rerank_ms = round((time.perf_counter() - t_r) * 1000.0, 2)

        before = self._postprocess_results(before_raw, request)
        after = self._postprocess_results(after_raw, request)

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
        deduplicate: bool = True,
        expand_neighbors: bool = False,
        filters: dict[str, Any] | None = None,
    ) -> RagAnswerResponse:
        """Retrieve relevant context and generate a grounded answer with citations."""
        search_resp = self.search(
            SearchRequest(
                query=query,
                mode=mode,
                top_k=top_k,
                candidate_k=max(self.settings.candidate_top_k, top_k * 4),
                deduplicate=deduplicate,
                expand_neighbors=expand_neighbors,
                filters=filters,
            )
        )
        assembled = assemble_context(
            search_resp.results,
            deduplicate=deduplicate,
            dedup_threshold=self.settings.dedup_threshold,
            max_chunks_per_doc=self.settings.max_chunks_per_doc,
            max_context_chars=self.settings.max_context_chars,
        )

        t_gen = time.perf_counter()
        answer_text, backend_label, abstained, verified, ctx_preview = self.generator.generate(
            query, assembled
        )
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
            abstained=abstained,
            verified_citations=verified,
            context_preview=ctx_preview,
            citations=build_citations(assembled),
            retrieved_chunks=assembled,
            timings=timings,
        )
