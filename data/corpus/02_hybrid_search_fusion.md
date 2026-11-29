---
title: Hybrid Search Architecture and Fusion Strategies
category: retrieval
doc_id: hybrid-search-fusion
---

## Why Single-Stage Dense Retrieval Fails on Identifiers
Bi-encoder embedding models compress entire passages into a single fixed-width vector. While effective at capturing semantic paraphrases, dense vectors struggle with out-of-vocabulary tokens such as SKUs, Kubernetes flags, error codes like `ERR_RATE_LIMIT_429`, and exact function signatures. Sparse BM25 retrieval excels on these exact lexical signals.

## Reciprocal Rank Fusion Mechanics
Reciprocal Rank Fusion (RRF) merges ranked lists from heterogeneous retrievers without requiring score calibration. For each document $d$, the fused score is $\sum_i \frac{w_i}{k + \text{rank}_i(d)}$, where $k$ is a smoothing constant typically set to 60. Because RRF depends solely on ordinal rank positions, a document ranked #1 in BM25 and #12 in dense search outranks documents appearing in only one list.

## Choosing Weighted Score Fusion Over RRF
Use min-max normalized weighted linear fusion instead of RRF when score magnitudes carry meaningful confidence gaps—for example, when a dense cosine similarity of 0.94 should dominate a weak 0.21 match even if both sit at rank #1 for different queries. RRF discards score margins and treats a narrow 0.01 lead identically to a 0.40 lead, whereas normalized score fusion preserves confidence separation when distributions are well-behaved.

## Cross-Encoder Reranking Bottlenecks and Batching
Cross-encoders jointly attend across query and passage tokens, making them far more accurate than bi-encoders at distinguishing subtle distractors. However, running cross-encoder inference synchronously one pair at a time causes tail latency spikes under concurrent FastAPI traffic. Fix this by capping `candidate_top_k` at 20 to 30 chunks, enforcing `max_length=512`, and scoring all candidate pairs in a single batched `model.predict(pairs)` call.
