---
title: PostgreSQL Connection Pooling and Query Safety
category: databases
doc_id: postgres-pooling
---

## PgBouncer Transaction Pooling vs Session Pooling
Under transaction pooling (`pool_mode = transaction`), PgBouncer returns the server connection to the pool immediately after `COMMIT` or `ROLLBACK`. Consequently, session-level `SET hnsw.ef_search = 100;` statements leak across tenants or fail; always use `SET LOCAL` inside an explicit `BEGIN ... COMMIT` transaction block.

## Sizing Connection Pools Safely
Opening hundreds of direct PostgreSQL backends wastes ~10 MB RAM per process and triggers context-switching thrash. Size the application connection pool using `(2 * cpu_cores) + effective_spindle_count`, typically 10 to 25 active connections per database primary, and place PgBouncer in front of serverless or multi-worker FastAPI pods.

## Avoiding Long-Running Transactions During Vector Upserts
Wrapping 50,000 chunk embeddings inside a single massive transaction holds back PostgreSQL's `xmin` horizon, preventing autovacuum from reclaiming dead tuples and bloating HNSW pages. Batch vector upserts into commits of 250 to 500 chunks with `statement_timeout = '15s'`.

## Metadata Filter Cardinality and Partial Indexes
When 90% of queries filter on `category = 'security'` or `tenant_id`, a standard HNSW scan over all rows post-filters too aggressively and returns fewer than `top_k` results. Create partial HNSW indexes per high-volume tenant or enable pgvector `hnsw.iterative_scan` alongside a B-tree index on `tenant_id`.
