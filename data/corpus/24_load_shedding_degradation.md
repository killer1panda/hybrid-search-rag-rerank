---
title: API Gateway Load Shedding and Graceful Degradation
category: backend
doc_id: load-shedding-degradation
---

## Adaptive Concurrency Limits Over Static Rate Limits
Static `requests_per_second` limits reject legitimate traffic when backend latency is healthy yet fail to protect saturated downstream workers when queries suddenly take 10x longer. Implement Little's Law adaptive concurrency limiting (`AIMD` or Vegas) that shrinks the in-flight semaphore whenever p95 latency rises above baseline.

## Fallback from Reranker to Hybrid RRF Under Load
During extreme traffic bursts where cross-encoder CPU queues exceed the 250 ms SLO budget, shed only the second-stage reranker rather than failing the entire search request with `HTTP 503`. Returning Stage-1 Hybrid RRF results preserves 90%+ recall within 20 ms while the cluster scales out.

## Priority Queuing for Interactive vs Batch Ingestion
Never allow bulk `/ingest` jobs to starve interactive `/search` threads on the same Uvicorn worker pool or database primary. Route batch indexing to a separate low-priority worker deployment with dedicated DB connection quotas.
