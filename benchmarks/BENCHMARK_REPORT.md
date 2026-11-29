# Hybrid Search RAG with Cross-Encoder Reranking — Benchmark Report

- **Generated (UTC)**: `2026-11-29T18:55:13.448674+00:00`
- **Corpus**: `24` documents / `85` chunks
- **Evaluation Set**: `36` curated queries (`lexical`, `semantic`, `precision_distractor`)
- **Embedding Model**: `BAAI/bge-small-en-v1.5`
- **Cross-Encoder Reranker**: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- **Vector Backend**: `chroma` | **RRF `k`**: `60` | **Candidate Pool**: `top_25`

![Retrieval Benchmark Chart](./benchmark_chart.svg)

## Headline Results (Before vs. After Reranking)

| Retrieval Pipeline | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 | NDCG@10 | p50 Latency | p95 Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 (Sparse Only) | 0.9167 | 0.9583 | 0.9583 | 0.9722 | 0.9722 | 0.9642 | 0.3 ms | 0.4 ms |
| Dense Bi-Encoder Only | 0.7778 | 0.9722 | 0.9722 | 0.9861 | 0.8935 | 0.9062 | 14.6 ms | 24.6 ms |
| Hybrid RRF (**Before Rerank**) | 0.8611 | 0.9444 | 0.9583 | 0.9722 | 0.9444 | 0.9336 | 13.6 ms | 18.6 ms |
| Hybrid RRF + Cross-Encoder (**After Rerank**) | 0.9167 | 0.9861 | 1.0000 | 1.0000 | 0.9861 | 0.9816 | 156.7 ms | 289.8 ms |

### Net Reranker Gains (`hybrid_rerank` vs. `hybrid_rrf`)

- **Recall@1**: `+0.0556 (+6.5%)`
- **Recall@3**: `+0.0417 (+4.4%)`
- **Recall@5**: `+0.0417 (+4.4%)`
- **MRR@10**: `+0.0417 (+4.4%)`
- **NDCG@10**: `+0.0480 (+5.1%)`
- **Latency Overhead (p50)**: `+143.1 ms`

## Breakdown by Query Category

| Category | Pipeline | Recall@1 | Recall@3 | MRR@10 | NDCG@10 |
|---|---|---:|---:|---:|---:|
| `lexical` | BM25 | 0.9167 | 1.0000 | 1.0000 | 1.0000 |
| `lexical` | Dense | 0.8333 | 0.9167 | 0.9167 | 0.9202 |
| `lexical` | Hybrid (Before) | 0.9167 | 0.9167 | 1.0000 | 0.9863 |
| `lexical` | Hybrid + Rerank (After) | 0.9167 | 1.0000 | 1.0000 | 1.0000 |
| `precision_distractor` | BM25 | 0.9643 | 0.9643 | 1.0000 | 0.9938 |
| `precision_distractor` | Dense | 0.8214 | 1.0000 | 0.9286 | 0.9447 |
| `precision_distractor` | Hybrid (Before) | 0.8929 | 0.9643 | 0.9643 | 0.9697 |
| `precision_distractor` | Hybrid + Rerank (After) | 0.9643 | 0.9643 | 1.0000 | 0.9961 |
| `semantic` | BM25 | 0.8750 | 0.9375 | 0.9375 | 0.9248 |
| `semantic` | Dense | 0.7188 | 0.9688 | 0.8542 | 0.8673 |
| `semantic` | Hybrid (Before) | 0.8125 | 0.9375 | 0.9062 | 0.8823 |
| `semantic` | Hybrid + Rerank (After) | 0.8750 | 1.0000 | 0.9688 | 0.9620 |

## Notable Query Rank Transitions (Before → After Reranking)

| Query ID | Category | Query | Hybrid Rank | Reranked Rank | Δ Rank |
|---|---|---|---:|---:|---:|
| `q06` | `semantic` | How do you merge lexical and vector rankings when their raw similarity scores live on incompatible scales? | >10 | 2 | +9 |
| `q24` | `precision_distractor` | Which metric scores graded relevance across every position in top K rather than only the first match? | 2 | 1 | +1 |
| `q36` | `semantic` | What should our search API do during traffic spikes if cross-encoder CPU queues exceed 250 ms? | 2 | 1 | +1 |
