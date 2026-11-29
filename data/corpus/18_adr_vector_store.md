---
title: ADR-014 Selecting Chroma vs pgvector for RAG Storage
category: databases
doc_id: adr-014-vector-store
---

## Decision Summary
Use ChromaDB in embedded persistent mode for single-node local development and CI integration tests, while targeting PostgreSQL with `pgvector` for multi-replica production deployments requiring ACID transactions, relational joins, and PgBouncer connection pooling.

## Operational Tradeoffs of Embedded Chroma
Embedded Chroma stores HNSW segments and SQLite metadata on local disk (`CHROMA_PERSIST_DIR`), eliminating external container dependencies. However, horizontal scaling across multiple FastAPI replicas requires either Chroma client-server mode or migrating to a shared PostgreSQL primary with pgvector.

## Hybrid Query Execution in PostgreSQL
When running `pgvector`, store both the `VECTOR(384)` embedding and a generated `TSVECTOR` column in the same `document_chunks` table. While PostgreSQL `ts_rank_cd` offers native full-text search, Python `BM25Okapi` provides superior IDF saturation and compound symbol preservation over domain-specific corpora.
