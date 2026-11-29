---
title: PostgreSQL Vacuum, Bloat, and Index Maintenance
category: databases
doc_id: postgres-vacuum-maintenance
---

## Autovacuum Tuning for High-Churn Vector Tables
Frequent document re-ingestion creates dead tuples in `document_chunks`. Tune per-table autovacuum thresholds (`autovacuum_vacuum_scale_factor = 0.05`, `autovacuum_analyze_scale_factor = 0.02`) so PostgreSQL reclaims dead heap pages and updates planner statistics before sequential scans replace index scans.

## Reindexing HNSW Without Downtime
Over months of deletes and updates, HNSW graph connectivity degrades and recall slowly drops. Run `REINDEX INDEX CONCURRENTLY idx_document_chunks_embedding_hnsw;` during low-traffic windows to rebuild the graph without blocking concurrent `SELECT` similarity queries.

## Monitoring Index Cache Hit Ratio
Vector similarity search slows down dramatically when the HNSW graph spills out of `shared_buffers` and OS page cache onto disk. Alert when `idx_blks_hit / (idx_blks_hit + idx_blks_read)` falls below `0.99`, and size database instance RAM to hold the entire active HNSW index in memory.
