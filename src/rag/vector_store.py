"""Vector store abstractions supporting ChromaDB and PostgreSQL pgvector."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol

from rag.models import DocumentChunk


class VectorStore(Protocol):
    """Protocol for dense vector storage backends."""

    def upsert(self, chunks: list[DocumentChunk], embeddings: list[list[float]]) -> None: ...

    def delete_by_doc_ids(self, doc_ids: list[str]) -> None: ...

    def clear(self) -> None: ...

    def count(self) -> int: ...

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
    items = [{k: v} for k, v in filters.items()]
    if len(items) == 1:
        return items[0]
    return {"$and": items}


class ChromaVectorStore:
    """Persistent ChromaDB vector store using cosine similarity."""

    def __init__(self, persist_dir: Path, collection_name: str = "engineering_kb") -> None:
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        self.persist_dir = persist_dir
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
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
        self._collection.upsert(
            ids=[c.chunk_id for c in chunks],
            embeddings=embeddings,
            documents=[c.content for c in chunks],
            metadatas=[_sanitize_chroma_metadata(c.metadata) for c in chunks],
        )

    def delete_by_doc_ids(self, doc_ids: list[str]) -> None:
        if not doc_ids:
            return
        self._collection.delete(where={"doc_id": {"$in": doc_ids}})

    def clear(self) -> None:
        self._client.delete_collection(name=self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        return int(self._collection.count())

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 25,
        filters: dict[str, Any] | None = None,
    ) -> list[tuple[DocumentChunk, float]]:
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
    """PostgreSQL + pgvector store backed by HNSW cosine distance index."""

    def __init__(self, database_url: str, embedding_dim: int = 384) -> None:
        self.database_url = database_url
        self.embedding_dim = embedding_dim
        self._ensure_schema()

    def _connect(self):
        import psycopg
        from pgvector.psycopg import register_vector

        conn = psycopg.connect(self.database_url, autocommit=True)
        register_vector(conn)
        return conn

    def _ensure_schema(self) -> None:
        with self._connect() as conn, conn.cursor() as cur:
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

    def upsert(self, chunks: list[DocumentChunk], embeddings: list[list[float]]) -> None:
        if not chunks:
            return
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
        with self._connect() as conn, conn.cursor() as cur:
            for chunk, vec in zip(chunks, embeddings):
                cur.execute(
                    sql,
                    (
                        chunk.chunk_id,
                        chunk.doc_id,
                        chunk.title,
                        chunk.section,
                        chunk.content,
                        chunk.chunk_index,
                        json.dumps(chunk.metadata),
                        vec,
                    ),
                )

    def delete_by_doc_ids(self, doc_ids: list[str]) -> None:
        if not doc_ids:
            return
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM document_chunks WHERE doc_id = ANY(%s);", (doc_ids,))

    def clear(self) -> None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("TRUNCATE TABLE document_chunks;")

    def count(self) -> int:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM document_chunks;")
            row = cur.fetchone()
            return int(row[0]) if row else 0

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 25,
        filters: dict[str, Any] | None = None,
    ) -> list[tuple[DocumentChunk, float]]:
        where_clause = ""
        params: list[Any] = [query_embedding]
        if filters:
            where_clause = "WHERE metadata @> %s::jsonb"
            params.append(json.dumps(filters))
        params.extend([query_embedding, top_k])

        sql = f"""
            SELECT chunk_id, doc_id, title, section, content, chunk_index, metadata,
                   1.0 - (embedding <=> %s::vector) AS similarity
            FROM document_chunks
            {where_clause}
            ORDER BY embedding <=> %s::vector
            LIMIT %s;
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()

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
