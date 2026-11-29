---
title: BM25 Tokenization and Stopword Pitfalls
category: retrieval
doc_id: bm25-tokenization
---

## BM25 Length Normalization Parameters k1 and b
In BM25Okapi, `k1` (typically 1.2 to 2.0) controls term frequency saturation—higher `k1` rewards repeated occurrences more strongly—while `b` (typically 0.75) penalizes long documents relative to average corpus length. Setting `b = 0` disables document length normalization entirely.

## Preserving Compound Technical Symbols in BM25
Aggressive regex tokenizers that strip underscores, dots, and hyphens destroy exact-match precision for queries like `X-Signature-256`, `hnsw.ef_search`, or `ERR_JWT_CLOCK_SKEW`. Emit both the intact compound token and its alphanumeric sub-tokens so exact identifiers receive maximum IDF weight while partial queries still match.

## Why Stopword Stripping Breaks Code Search
Standard English stopword lists drop tokens such as `not`, `in`, `is`, `or`, and `for`. In technical search over SQL or API documentation, stripping `not` or `in` breaks queries like `"WHERE id NOT IN"` or `"is not null index scan"`. Keep domain-critical operators or tune stopword lists empirically.
