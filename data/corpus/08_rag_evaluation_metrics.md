---
title: Information Retrieval Evaluation Metrics Standard
category: evaluation
doc_id: rag-evaluation-metrics
---

## Recall@K and Hit Rate Definitions
Recall@K measures the fraction of ground-truth relevant chunks for a query that appear anywhere within the top K retrieved results. When each query has multiple relevant chunks, Recall@K increases monotonically with K. Hit Rate@K is the binary version indicating whether at least one relevant chunk appears in the top K.

## Mean Reciprocal Rank (MRR)
Mean Reciprocal Rank (MRR@K) evaluates how high the first relevant passage is ranked: for query $q$, $\text{RR}(q) = \frac{1}{\text{rank}_q}$ if a relevant item appears within the top K, or 0 otherwise. Moving the true answer from rank #4 to rank #1 raises reciprocal rank from 0.25 to 1.00, directly capturing user-perceived ranking quality and first-page precision.

## Normalized Discounted Cumulative Gain (NDCG)
Unlike MRR, which only inspects the first relevant hit, NDCG@K accounts for graded relevance labels (e.g., 2 for exact answer, 1 for partial context, 0 for distractor) across all K positions. Logarithmic rank discounting penalizes placing highly relevant passages below partially relevant ones.

## Avoiding Data Leakage in Retrieval Benchmarks
Never evaluate retrieval parameters using synthetic queries generated verbatim by copying sentences from target chunks; lexical overlap inflates BM25 artificially. Instead, author realistic user questions phrased differently from the corpus, include negative distractor sections sharing identical buzzwords, and track before-and-after metrics across identical candidate pools.
