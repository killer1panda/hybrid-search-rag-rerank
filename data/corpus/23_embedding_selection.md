---
title: Embedding Model Selection and Domain Adaptation
category: retrieval
doc_id: embedding-selection
---

## Bi-Encoder vs Cross-Encoder Architecture
A bi-encoder embeds queries and documents independently into fixed vectors, enabling sub-20ms ANN search over millions of passages, but cannot model fine-grained token-to-token interactions. A cross-encoder concatenates `[CLS] query [SEP] passage [SEP]` through full self-attention—too slow for full-corpus scan, ideal for reranking the top 25 candidates.

## Symmetric vs Asymmetric Retrieval Prompts
Models like `BAAI/bge-small-en-v1.5` are trained asymmetrically: documents are embedded directly without prefixes, whereas short user queries receive the instruction `"Represent this sentence for searching relevant passages: "`. Omitting this prefix on queries reduces cosine separation on short keyword-like questions.

## When to Fine-Tune Embeddings on Domain Logs
Before fine-tuning a bi-encoder with MultipleNegativesRankingLoss, verify whether a zero-shot hybrid BM25 + Cross-Encoder pipeline already resolves domain jargon. Only invest in domain fine-tuning if `Recall@25` (candidate pool recall before reranking) falls below 0.90 on production query logs.
