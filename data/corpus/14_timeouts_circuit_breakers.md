---
title: Service Timeouts, Retries, and Circuit Breakers
category: backend
doc_id: timeouts-circuit-breakers
---

## Cascading Failure from Unbounded Retries
When a downstream embedding service slows down, naive client retries multiply incoming load by the retry factor and push the system into metastable failure. Always cap retry amplification with a per-client retry budget (maximum 10% extra traffic) and propagate remaining request deadlines via `X-Deadline-MS` headers.

## Circuit Breaker State Machine
A circuit breaker tracks rolling failure ratios over a sliding window and transitions from `CLOSED` to `OPEN` when error rates cross 50% over at least 20 requests. While `OPEN`, calls fail fast without touching the downstream socket until a cooldown timer moves the breaker to `HALF_OPEN` to probe recovery with a single canary request.

## Distinguishing Connect Timeout vs Read Timeout
Set aggressive TCP connect timeouts (1–2 seconds) separately from read timeouts (15–30 seconds for LLM streaming). A tight connect timeout immediately detects unreachable dead pods during rolling deployments, while a generous read timeout avoids aborting slow-but-healthy generation streams.
