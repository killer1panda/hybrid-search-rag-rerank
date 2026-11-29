---
title: PostgreSQL pgvector Indexing and Tuning Guide
category: databases
doc_id: pgvector-indexing
---

## Overview of pgvector Index Types
PostgreSQL's pgvector extension supports exact sequential scans as well as two approximate nearest neighbor (ANN) index types: IVFFlat and HNSW. Exact scans guarantee 100% recall but scale linearly with table size, whereas ANN indexes trade a small amount of recall for sub-10ms latency on hundreds of thousands of embeddings.

## IVFFlat Index Configuration
IVFFlat partitions the vector space into Voronoi cells using k-means clustering. You must populate the table before building an IVFFlat index so centroids reflect the actual distribution. A common rule of thumb is `lists = rows / 1000` for tables under one million rows. At query time, `SET LOCAL ivfflat.probes = 10` controls how many inverted lists are scanned.

## HNSW Index Build Parameters
HNSW constructs a multi-layer navigable small-world graph without requiring a training step on populated data. Two build-time options govern index quality and memory footprint: `m` (maximum connections per node per layer, default 16) and `ef_construction` (candidate list size during graph construction, default 64). Increasing `ef_construction` to 128 or 200 improves graph quality at the expense of slower index creation.

## HNSW Query-Time Recall Tuning
To increase recall on an existing HNSW index without rebuilding it, adjust `hnsw.ef_search` inside a transaction using `SET LOCAL hnsw.ef_search = 100;`. The default value is 40. Raising `ef_search` expands the dynamic candidate queue during graph traversal, improving Recall@10 at a modest latency cost. When combining `WHERE` metadata filters with `ORDER BY embedding <=> $1`, enable `SET LOCAL hnsw.iterative_scan = relaxed_order;` in pgvector 0.8+ to avoid under-filled result sets.

## Error Code ERR_PGVEC_409 Dimension Mismatch
When upserting embeddings into a `VECTOR(384)` column, mismatched model dimensions trigger `ERR_PGVEC_409` or PostgreSQL `expected 384 dimensions, not 768`. Always store `embedding_model` and `embedding_dim` in a collection registry table and validate vector length in the ingestion worker prior to issuing `INSERT ... ON CONFLICT`.
