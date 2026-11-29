"""Vector store abstractions supporting ChromaDB and PostgreSQL pgvector."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Protocol

from rag.models import DocumentChunk


class VectorStore(Protocol):
    """Protocol for dense vector storage backends."""

    def upsert(self, chunks: list[DocumentChunk], embeddings: list[list[float]]) -> None: ...

    def delete_by_doc_ids(self, doc_ids: list[str]) -> None: ...

    def clear(self) -> None: ...

    def count(self) -> int: ...

    def get_all_embeddings(self) -> tuple[list[str], list[list[float]]]: ...

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 25,
        filters: dict[str, Any] | None = None,
    ) -> list[tuple[DocumentChunk, float]]: ...


def _sanitize_chroma_metadata(meta: dict[str, Any]) -> dict[str, str | int | float | bool]:
    clean: dict[str, str | int | float | bool] = {}
    for key, val in meta.items():
        if isinstance(val, (str, int, float, bool)):
            clean[key] = val
        elif val is not None:
            clean[key] = json.dumps(val)
    return clean


def _chroma_where(filters: dict[str, Any] | None) -> dict[str, Any] | None:
    if not filters:
        return None
    items: list[dict[str, Any]] = []
    for k, v in filters.items():
        if isinstance(v, (list, tuple, set)):
            items.append({k: {"$in": list(v)}})
        else:
            items.append({k: v})
    if len(items) == 1:
        return items[0]
    return {"$and": items}


def _validate_dimensions(embeddings: list[list[float]], expected_dim: int) -> None:
    for idx, vec in enumerate(embeddings):
        if len(vec) != expected_dim:
            raise ValueError(
                f"ERR_PGVEC_409: embedding[{idx}] has dimension {len(vec)}, expected {expected_dim}."
            )


class ChromaVectorStore:
    """Thread-safe persistent ChromaDB vector store using cosine similarity."""

    def __init__(
        self,
        persist_dir: Path,
        collection_name: str = "engineering_kb",
        embedding_dim: int = 384,
        batch_size: int = 500,
    ) -> None:
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        self.persist_dir = persist_dir
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.embedding_dim = embedding_dim
        self.batch_size = batch_size
        self._lock = threading.RLock()
        self._client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert(self, chunks: list[DocumentChunk], embeddings: list[list[float]]) -> None:
        if not chunks:
            return
        _validate_dimensions(embeddings, self.embedding_dim)
        with self._lock:
            for start in range(0, len(chunks), self.batch_size):
                end = start + self.batch_size
                batch_chunks = chunks[start:end]
                batch_vecs = embeddings[start:end]
                self._collection.upsert(
                    ids=[c.chunk_id for c in batch_chunks],
                    embeddings=batch_vecs,
                    documents=[c.content for c in batch_chunks],
                    metadatas=[_sanitize_chroma_metadata(c.metadata) for c in batch_chunks],
                )

    def delete_by_doc_ids(self, doc_ids: list[str]) -> None:
        if not doc_ids:
            return
        with self._lock:
            self._collection.delete(where={"doc_id": {"$in": doc_ids}})

    def clear(self) -> None:
        with self._lock:
            self._client.delete_collection(name=self.collection_name)
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )

    def count(self) -> int:
        with self._lock:
            return int(self._collection.count())

    def get_all_embeddings(self) -> tuple[list[str], list[list[float]]]:
        with self._lock:
            if self._collection.count() == 0:
                return [], []
            raw = self._collection.get(include=["embeddings"])
            ids = list(raw.get("ids") or [])
            embs = raw.get("embeddings")
            if embs is None:
                return [], []
            vectors = [list(map(float, v)) for v in embs]
            return ids, vectors

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 25,
        filters: dict[str, Any] | None = None,
    ) -> list[tuple[DocumentChunk, float]]:
        _validate_dimensions([query_embedding], self.embedding_dim)
        with self._lock:
            total = self.count()
            if total == 0:
                return []

            n_results = min(top_k, total)
            raw = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                where=_chroma_where(filters),
                include=["documents", "metadatas", "distances"],
            )

        ids = raw.get("ids", [[]])[0]
        docs = raw.get("documents", [[]])[0]
        metas = raw.get("metadatas", [[]])[0]
        distances = raw.get("distances", [[]])[0]

        results: list[tuple[DocumentChunk, float]] = []
        for chunk_id, content, meta, dist in zip(ids, docs, metas, distances):
            meta_dict = dict(meta or {})
            similarity = max(0.0, 1.0 - float(dist))
            chunk = DocumentChunk(
                chunk_id=chunk_id,
                doc_id=str(meta_dict.get("doc_id", "")),
                title=str(meta_dict.get("title", "")),
                section=str(meta_dict.get("section", "")),
                content=content,
                chunk_index=int(meta_dict.get("chunk_index", 0)),
                metadata=meta_dict,
            )
            results.append((chunk, similarity))
        return results


class PgVectorStore:
    """PostgreSQL + pgvector store backed by HNSW cosine distance and TSVECTOR GIN indexes."""

    def __init__(
        self,
        database_url: str,
        embedding_dim: int = 384,
        ef_search: int = 100,
        iterative_scan: bool = True,
        batch_size: int = 250,
    ) -> None:
        self.database_url = database_url
        self.embedding_dim = embedding_dim
        self.ef_search = ef_search
        self.iterative_scan = iterative_scan
        self.batch_size = batch_size
        self._ensure_schema()

    def _connect(self, autocommit: bool = True):
        import psycopg
        from pgvector.psycopg import register_vector

        conn = psycopg.connect(self.database_url, autocommit=autocommit)
        register_vector(conn)
        return conn

    def _ensure_schema(self) -> None:
        with self._connect(autocommit=True) as conn, conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS document_chunks (
                    chunk_id    TEXT PRIMARY KEY,
                    doc_id      TEXT NOT NULL,
                    title       TEXT NOT NULL,
                    section     TEXT NOT NULL DEFAULT '',
                    content     TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    metadata    JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                    embedding   VECTOR({self.embedding_dim}) NOT NULL,
                    tsv         TSVECTOR GENERATED ALWAYS AS (
                                    to_tsvector(
                                        'english',
                                        coalesce(title, '') || ' ' || coalesce(section, '') || ' ' || content
                                    )
                                ) STORED,
                    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_document_chunks_embedding_hnsw
                    ON document_chunks USING hnsw (embedding vector_cosine_ops)
                    WITH (m = 16, ef_construction = 64);
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_document_chunks_tsv_gin
                    ON document_chunks USING gin (tsv);
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_document_chunks_metadata_gin
                    ON document_chunks USING gin (metadata);
                """
            )

    def upsert(self, chunks: list[DocumentChunk], embeddings: list[list[float]]) -> None:
        if not chunks:
            return
        _validate_dimensions(embeddings, self.embedding_dim)
        sql = """
            INSERT INTO document_chunks (
                chunk_id, doc_id, title, section, content, chunk_index, metadata, embedding
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s)
            ON CONFLICT (chunk_id) DO UPDATE SET
                doc_id = EXCLUDED.doc_id,
                title = EXCLUDED.title,
                section = EXCLUDED.section,
                content = EXCLUDED.content,
                chunk_index = EXCLUDED.chunk_index,
                metadata = EXCLUDED.metadata,
                embedding = EXCLUDED.embedding;
        """
        rows = [
            (
                chunk.chunk_id,
                chunk.doc_id,
                chunk.title,
                chunk.section,
                chunk.content,
                chunk.chunk_index,
                json.dumps(chunk.metadata, default=str),
                vec,
            )
            for chunk, vec in zip(chunks, embeddings)
        ]
        for start in range(0, len(rows), self.batch_size):
            batch = rows[start : start + self.batch_size]
            with self._connect(autocommit=False) as conn, conn.cursor() as cur:
                cur.execute("SET LOCAL statement_timeout = '15s';")
                cur.executemany(sql, batch)
                conn.commit()

    def delete_by_doc_ids(self, doc_ids: list[str]) -> None:
        if not doc_ids:
            return
        with self._connect(autocommit=True) as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM document_chunks WHERE doc_id = ANY(%s);", (doc_ids,))

    def clear(self) -> None:
        with self._connect(autocommit=True) as conn, conn.cursor() as cur:
            cur.execute("TRUNCATE TABLE document_chunks;")

    def count(self) -> int:
        with self._connect(autocommit=True) as conn, conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM document_chunks;")
            row = cur.fetchone()
            return int(row[0]) if row else 0

    def get_all_embeddings(self) -> tuple[list[str], list[list[float]]]:
        with self._connect(autocommit=True) as conn, conn.cursor() as cur:
            cur.execute("SELECT chunk_id, embedding FROM document_chunks ORDER BY chunk_id;")
            rows = cur.fetchall()
        ids = [str(r[0]) for r in rows]
        vecs = [list(map(float, r[1])) for r in rows]
        return ids, vecs

    def _build_filter_sql(self, filters: dict[str, Any] | None) -> tuple[str, list[Any]]:
        if not filters:
            return "", []
        clauses: list[str] = []
        params: list[Any] = []
        for key, val in filters.items():
            if isinstance(val, (list, tuple, set)):
                clauses.append("metadata->>%s = ANY(%s)")
                params.extend([key, [str(x) for x in val]])
            else:
                clauses.append("metadata @> %s::jsonb")
                params.append(json.dumps({key: val}))
        return "WHERE " + " AND ".join(clauses), params

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 25,
        filters: dict[str, Any] | None = None,
    ) -> list[tuple[DocumentChunk, float]]:
        _validate_dimensions([query_embedding], self.embedding_dim)
        where_clause, filter_params = self._build_filter_sql(filters)
        params: list[Any] = [query_embedding, *filter_params, query_embedding, top_k]

        sql = f"""
            SELECT chunk_id, doc_id, title, section, content, chunk_index, metadata,
                   1.0 - (embedding <=> %s::vector) AS similarity
            FROM document_chunks
            {where_clause}
            ORDER BY embedding <=> %s::vector
            LIMIT %s;
        """
        with self._connect(autocommit=False) as conn, conn.cursor() as cur:
            cur.execute(f"SET LOCAL hnsw.ef_search = {int(self.ef_search)};")
            if filters and self.iterative_scan:
                cur.execute("SET LOCAL hnsw.iterative_scan = relaxed_order;")
            cur.execute(sql, params)
            rows = cur.fetchall()
            conn.commit()

        return self._rows_to_chunks(rows)

    def search_fts(
        self,
        query: str,
        top_k: int = 25,
        filters: dict[str, Any] | None = None,
    ) -> list[tuple[DocumentChunk, float]]:
        """Native PostgreSQL TSVECTOR full-text search fallback."""
        where_clause, filter_params = self._build_filter_sql(filters)
        fts_pred = "tsv @@ websearch_to_tsquery('english', %s)"
        full_where = f"{where_clause} AND {fts_pred}" if where_clause else f"WHERE {fts_pred}"
        params: list[Any] = [query, *filter_params, query, query, top_k]
        sql = f"""
            SELECT chunk_id, doc_id, title, section, content, chunk_index, metadata,
                   ts_rank_cd(tsv, websearch_to_tsquery('english', %s)) AS rank_score
            FROM document_chunks
            {full_where}
            ORDER BY rank_score DESC
            LIMIT %s;
        """
        with self._connect(autocommit=True) as conn, conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
        return self._rows_to_chunks(rows)

    @staticmethod
    def _rows_to_chunks(rows: list[tuple[Any, ...]]) -> list[tuple[DocumentChunk, float]]:
        results: list[tuple[DocumentChunk, float]] = []
        for chunk_id, doc_id, title, section, content, chunk_index, meta, sim in rows:
            chunk = DocumentChunk(
                chunk_id=chunk_id,
                doc_id=doc_id,
                title=title,
                section=section,
                content=content,
                chunk_index=int(chunk_index),
                metadata=dict(meta or {}),
            )
            results.append((chunk, float(sim)))
        return results
