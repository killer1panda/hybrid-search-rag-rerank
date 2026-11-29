---
title: Observability, Tracing, and Latency Budgets
category: observability
doc_id: observability-tracing
---

## OpenTelemetry Spans for RAG Pipelines
Instrument every retrieval request with nested OpenTelemetry spans: `rag.bm25`, `rag.embed_query`, `rag.vector_search`, `rag.rrf_fusion`, `rag.cross_encoder_rerank`, and `rag.llm_generate`. Recording candidate counts and model identifiers as span attributes pinpoints whether a p99 latency regression came from vector index drift or reranker batch size.

## Latency Budget Breakdown for Real-Time Search
An interactive enterprise search endpoint targeting sub-250ms p95 total latency should budget ~5ms for BM25 lexical scoring, ~20ms for query embedding and HNSW vector lookup, ~2ms for Reciprocal Rank Fusion, and ~60–110ms for Cross-Encoder reranking over 25 candidates on CPU or <15ms on GPU.

## Structured JSON Logging and PII Redaction
Emit structured JSON logs containing `trace_id`, `query_hash`, `retrieval_mode`, `top_score`, and `timings_ms`. Never log raw unredacted user query strings or retrieved customer payloads directly in production `INFO` logs; scrub emails, bearer tokens, and national IDs via regex redactors before log export.

## Detecting Semantic Drift in Production
Monitor the rolling distribution of top-1 dense cosine similarity and cross-encoder logit scores daily. A sudden downward shift in cross-encoder logits paired with rising zero-hit BM25 queries indicates either newly ingested vocabulary outside the embedding domain or an unindexed corpus schema migration.
