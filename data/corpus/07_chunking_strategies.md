---
title: Document Chunking and Context Assembly
category: retrieval
doc_id: chunking-strategies
---

## Fixed-Size vs Structural Header Chunking
Fixed-character windowing splits blindly across Markdown headings and tables, stripping away section context needed by downstream embeddings. Structural header splitting (`#`, `##`, `###`) preserves the document hierarchy as metadata breadcrumbs, followed by a bounded recursive splitter (500–700 characters with 80–100 character overlap) for long sections.

## Contextual Chunk Enrichment
Short chunks such as configuration snippets often lack standalone subject nouns—for example, a paragraph saying "Set `ef_search = 100` for higher recall" without mentioning `pgvector` or `HNSW`. Prepending `{title} — {section}` to the passage text before computing both BM25 tokens and dense embeddings eliminates this orphan-pronoun ambiguity.

## Parent-Child Document Retrieval
When small 250-token chunks maximize retrieval precision but lack surrounding explanation for LLM generation, store small child chunks in the vector index linked via `parent_id` to larger 1,200-token parent passages. Retrieve on child chunks, deduplicate by `parent_id`, and supply the parent window to the generator.

## Deduplication and Context Window Ordering
After reranking, adjacent overlapping chunks from the same document can waste prompt tokens and bias generation. Deduplicate consecutive chunks whose token Jaccard overlap exceeds 0.75, and place the highest-scoring passages at the beginning and end of the prompt to mitigate the "lost in the middle" attention decay.
