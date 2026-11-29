-- PostgreSQL + pgvector schema for Hybrid Search RAG
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS document_chunks (
    chunk_id      TEXT PRIMARY KEY,
    doc_id        TEXT NOT NULL,
    title         TEXT NOT NULL,
    section       TEXT NOT NULL DEFAULT '',
    content       TEXT NOT NULL,
    chunk_index   INTEGER NOT NULL,
    metadata      JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding     VECTOR(384) NOT NULL,
    tsv           TSVECTOR GENERATED ALWAYS AS (
                      to_tsvector('english', coalesce(title, '') || ' ' || coalesce(section, '') || ' ' || content)
                  ) STORED,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- HNSW index for fast approximate cosine similarity search
CREATE INDEX IF NOT EXISTS idx_document_chunks_embedding_hnsw
    ON document_chunks
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- GIN index for PostgreSQL native full-text search & metadata filtering
CREATE INDEX IF NOT EXISTS idx_document_chunks_tsv_gin
    ON document_chunks USING gin (tsv);

CREATE INDEX IF NOT EXISTS idx_document_chunks_metadata_gin
    ON document_chunks USING gin (metadata);

CREATE INDEX IF NOT EXISTS idx_document_chunks_doc_id
    ON document_chunks (doc_id);

CREATE INDEX IF NOT EXISTS idx_document_chunks_category
    ON document_chunks ((metadata->>'category'));
