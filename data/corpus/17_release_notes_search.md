---
title: Release Notes v2.17 to v2.19 Search Platform
category: incidents
doc_id: release-notes-search
---

## Release v2.17.0 Vector Index Upgrade
Upgraded pgvector from 0.6.2 to 0.8.0 across staging and production clusters. Added support for `hnsw.iterative_scan` and migrated embeddings from `all-MiniLM-L6-v2` to `BAAI/bge-small-en-v1.5` (both 384 dimensions). Rebuilt HNSW indexes with `m = 16` and `ef_construction = 128`.

## Release v2.18.0 Tokenizer Refactor (Reverted)
Attempted to simplify the sparse indexing pipeline by normalizing all non-alphanumeric characters to spaces and disabling `bm25_weight` temporarily during A/B testing. Reverted after `INC-2041` showed sharp Recall@5 degradation on exact error codes and kernel parameters.

## Release v2.19.0 Cross-Encoder Batching
Introduced `cross-encoder/ms-marco-MiniLM-L-6-v2` batched scoring over `candidate_top_k = 25` RRF candidates. Reduced p95 reranking latency from 310 ms to 145 ms on CPU nodes by enforcing `max_length=512` and disabling tokenizer parallelism contention.
