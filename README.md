# Hybrid Search RAG with Reranking (`RerankLab`)

A production-style two-stage **Hybrid Search RAG** platform combining **BM25** sparse retrieval, **Chroma / pgvector** dense vector search, **Reciprocal Rank Fusion (RRF)** & **Weighted Fusion**, **Cross-Encoder reranking**, a **FastAPI** API with Prometheus metrics & SSRF-safe ingestion, a **React + Tailwind v4 SaaS Workbench (`RerankLab`)**, and reproducible **Recall@K, MRR, MAP, & NDCG benchmarks**.

---

## Architecture

```mermaid
flowchart LR
    Q[User Query] --> BM25[BM25Okapi Sparse Index]
    Q --> EMB[Bi-Encoder: BAAI/bge-small-en-v1.5]
    EMB --> VEC[Vector Store: ChromaDB or pgvector HNSW]
    BM25 -->|Top 25| RRF[Reciprocal Rank Fusion / Weighted Fusion]
    VEC -->|Top 25| RRF
    RRF -->|Candidate Pool| CE[Cross-Encoder: ms-marco-MiniLM-L-6-v2]
    CE -->|Top K Reranked + Confidence| API[FastAPI + RerankLab SaaS UI]
    CE -->|XML Context + Citations| GEN[Grounded Answer Synthesizer]
```

### Key Capabilities
- **Two-Stage Hybrid Retrieval**:
  - **BM25 (`rank-bm25`)**: Lucene-smoothed IDF, title/section field boosting, compound technical symbol preservation (`hnsw.ef_search`, `ERR_PGVEC_409`), quoted phrase boosting, list/case-insensitive metadata filters, and crash-safe atomic persistence.
  - **Dual Vector Backends**: Zero-config **ChromaDB** (`VECTOR_BACKEND=chroma`) and **PostgreSQL + pgvector** (`VECTOR_BACKEND=pgvector`) with HNSW + `TSVECTOR` GIN + category indexes, `SET LOCAL hnsw.ef_search`, and `hnsw.iterative_scan`.
  - **Cross-Encoder Precision Gate**: `cross-encoder/ms-marco-MiniLM-L-6-v2` batched scoring, sigmoid probability calibration, Jaccard chunk deduplication, neighbor expansion, and low-confidence abstention gating.
- **FastAPI Backend & Security**:
  - TTL + LRU query cache, Prometheus `/metrics` & `/metrics/json`, `/history` query audit log, `X-Request-ID`, PII log redaction, sliding-window rate limiting (`429` + `Retry-After`), optional Bearer API key auth, streaming multipart `/ingest/file`, and SSRF-guarded `/ingest/url`.
- **SaaS Workbench UI (`RerankLab`)**:
  - **Search Lab** (Before vs. After diff, 5-mode switcher, latency waterfall, XML context viewer, inline 3D toggle, trace JSON export)
  - **3D Manifold** (Interactive Three.js WebGL SVD/PCA embedding space with live query beacon, Stage-1 RRF vs. Stage-2 Rerank trajectory beams, raycast tooltips, and click-to-inspect nodes)
  - **Benchmarks** (5-pipeline grouped comparison, `Win/Tie/Loss`, live re-evaluation, CSV export, weight sweep)
  - **Corpus & Ingest** (Markdown / File / Public URL ingestion, category chips, sortable inventory, delete confirmation)
  - **Document & Chunk Inspector Drawer** (clickable header status pill listing all documents & parsed chunks)
  - **API & SDK** (live cache/index telemetry + cURL / Python / TypeScript snippets)

See [`docs/IMPROVEMENTS_150.md`](./docs/IMPROVEMENTS_150.md) for the full 150-item engineering changelog.

---

## Published Before-and-After Benchmarks

Evaluated across **24 engineering documents (85 chunks)** and **36 curated queries** (`lexical`, `semantic`, `precision_distractor`) using `BAAI/bge-small-en-v1.5` and `cross-encoder/ms-marco-MiniLM-L-6-v2` (`RRF k = 60`, `candidate_k = 25`):

![Retrieval Benchmark Chart](./benchmarks/benchmark_chart.svg)

| Retrieval Pipeline | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 | MAP@10 | NDCG@10 | p50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 (Sparse Only) | 0.9167 | 0.9583 | 0.9583 | 0.9722 | 0.9722 | 0.9537 | 0.9605 | 1.1 ms |
| Dense Bi-Encoder Only | 0.7778 | 0.9722 | 0.9722 | 0.9861 | 0.8935 | 0.8790 | 0.9062 | 35.9 ms |
| Hybrid RRF (**Before Rerank**) | 0.8333 | 0.9306 | 0.9583 | 0.9722 | 0.9306 | 0.9067 | 0.9274 | 57.6 ms |
| Hybrid Weighted Linear | 0.9167 | 0.9444 | 0.9722 | 1.0000 | 0.9757 | 0.9572 | 0.9682 | 33.7 ms |
| **Hybrid RRF + Cross-Encoder (After)** | **0.9167** | **0.9861** | **1.0000** | **1.0000** | **0.9861** | **0.9745** | **0.9816** | **659.0 ms** |

### Net Reranker Gains (`hybrid_rerank` vs. `hybrid_rrf`)
- **Recall@1**: `+0.0834` (`0.8333 → 0.9167`, **+10.0%** relative; **+13.9 pts** over Dense-only)
- **Recall@3**: `+0.0555` (`0.9306 → 0.9861`)
- **Recall@5**: `+0.0417` (`0.9583 → 1.0000`, **100% Recall@5**)
- **MRR@10**: `+0.0555` (`0.9306 → 0.9861`, **+6.0%** relative; **+10.4%** over Dense-only)
- **MAP@10**: `+0.0678` (`0.9067 → 0.9745`)
- **NDCG@10**: `+0.0542` (`0.9274 → 0.9816`)
- **Query Win / Tie / Loss**: `4 wins / 32 ties / 0 losses`

Full details and query-level rank transitions are in [`benchmarks/BENCHMARK_REPORT.md`](./benchmarks/BENCHMARK_REPORT.md) and [`benchmarks/results.json`](./benchmarks/results.json).

---

## Quickstart

### 1. Install & Run Locally
```bash
make install
make dev
```
Open [http://127.0.0.1:8000](http://127.0.0.1:8000) to use `RerankLab`. On startup with an empty index, the app automatically ingests the 24 markdown documents in `data/corpus/` and warms up the embedding and reranker models.

### 2. Run Benchmarks (with CI Regression Gate)
```bash
make benchmark
```

### 3. Run with PostgreSQL + `pgvector` (Docker)
```bash
make docker-up
```

### 4. Run Tests & Linter
```bash
make test
make lint
```
