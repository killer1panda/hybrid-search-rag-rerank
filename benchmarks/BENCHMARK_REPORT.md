# Hybrid Search RAG with Cross-Encoder Reranking — Benchmark Report

- **Generated (UTC)**: `2026-11-29T19:58:30.376772+00:00`
- **Corpus**: `24` documents / `85` chunks
- **Evaluation Set**: `36` curated queries (`lexical`, `semantic`, `precision_distractor`)
- **Embedding Model**: `BAAI/bge-small-en-v1.5`
- **Cross-Encoder Reranker**: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- **Vector Backend**: `chroma` | **RRF `k`**: `60` | **Candidate Pool**: `top_25`

![Retrieval Benchmark Chart](./benchmark_chart.svg)

## Headline Results (Before vs. After Reranking)

| Retrieval Pipeline | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 | MAP@10 | NDCG@10 | p50 | p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 (Sparse Only) | 0.9167 | 0.9583 | 0.9583 | 0.9722 | 0.9722 | 0.9537 | 0.9605 | 1.1 ms | 6.2 ms |
| Dense Bi-Encoder Only | 0.7778 | 0.9722 | 0.9722 | 0.9861 | 0.8935 | 0.8790 | 0.9062 | 35.9 ms | 331.0 ms |
| Hybrid RRF (**Before Rerank**) | 0.8333 | 0.9306 | 0.9583 | 0.9722 | 0.9306 | 0.9067 | 0.9274 | 57.6 ms | 458.6 ms |
| Hybrid Weighted Linear | 0.9167 | 0.9444 | 0.9722 | 1.0000 | 0.9757 | 0.9572 | 0.9682 | 33.7 ms | 52.9 ms |
| Hybrid RRF + Cross-Encoder (**After Rerank**) | 0.9167 | 0.9861 | 1.0000 | 1.0000 | 0.9861 | 0.9745 | 0.9816 | 659.0 ms | 2618.4 ms |

### Net Reranker Gains (`hybrid_rerank` vs. `hybrid_rrf`)

- **Recall@1**: `+0.0834 (+10.0%)`
- **Recall@3**: `+0.0555 (+6.0%)`
- **Recall@5**: `+0.0417 (+4.4%)`
- **MRR@10**: `+0.0555 (+6.0%)`
- **MAP@10**: `+0.0678 (+7.5%)`
- **NDCG@10**: `+0.0542 (+5.8%)`
- **Query Win / Tie / Loss**: `4 wins / 32 ties / 0 losses`
- **Latency Overhead (p50)**: `+601.3 ms`

## Breakdown by Query Category

| Category | Queries | Pipeline | Recall@1 | Recall@3 | MRR@10 | NDCG@10 |
|---|---:|---|---:|---:|---:|---:|
| `lexical` | 6 | BM25 | 0.9167 | 1.0000 | 1.0000 | 1.0000 |
| `lexical` | 6 | Dense | 0.8333 | 0.9167 | 0.9167 | 0.9202 |
| `lexical` | 6 | Hybrid RRF (Before) | 0.9167 | 0.9167 | 1.0000 | 0.9863 |
| `lexical` | 6 | Hybrid Weighted | 0.9167 | 0.9167 | 1.0000 | 0.9908 |
| `lexical` | 6 | Hybrid + Rerank (After) | 0.9167 | 1.0000 | 1.0000 | 1.0000 |
| `precision_distractor` | 14 | BM25 | 0.9643 | 0.9643 | 1.0000 | 0.9946 |
| `precision_distractor` | 14 | Dense | 0.8214 | 1.0000 | 0.9286 | 0.9447 |
| `precision_distractor` | 14 | Hybrid RRF (Before) | 0.8214 | 0.9643 | 0.9286 | 0.9433 |
| `precision_distractor` | 14 | Hybrid Weighted | 0.9643 | 1.0000 | 1.0000 | 0.9974 |
| `precision_distractor` | 14 | Hybrid + Rerank (After) | 0.9643 | 0.9643 | 1.0000 | 0.9961 |
| `semantic` | 16 | BM25 | 0.8750 | 0.9375 | 0.9375 | 0.9158 |
| `semantic` | 16 | Dense | 0.7188 | 0.9688 | 0.8542 | 0.8673 |
| `semantic` | 16 | Hybrid RRF (Before) | 0.8125 | 0.9062 | 0.9062 | 0.8914 |
| `semantic` | 16 | Hybrid Weighted | 0.8750 | 0.9062 | 0.9453 | 0.9342 |
| `semantic` | 16 | Hybrid + Rerank (After) | 0.8750 | 1.0000 | 0.9688 | 0.9620 |

## Notable Query Rank Transitions (Before → After Reranking)

| Query ID | Category | Query | Hybrid Rank | Reranked Rank | Δ Rank |
|---|---|---|---:|---:|---:|
| `q06` | `semantic` | How do you merge lexical and vector rankings when their raw similarity scores live on incompatible scales? | >10 | 2 | +9 |
| `q24` | `precision_distractor` | Which metric scores graded relevance across every position in top K rather than only the first match? | 2 | 1 | +1 |
| `q26` | `precision_distractor` | Why does inserting 50,000 embeddings in one Postgres transaction bloat HNSW pages? | 2 | 1 | +1 |
| `q36` | `semantic` | What should our search API do during traffic spikes if cross-encoder CPU queues exceed 250 ms? | 2 | 1 | +1 |
