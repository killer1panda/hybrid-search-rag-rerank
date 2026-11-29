# Hybrid Search RAG with Reranking

A production-style two-stage **Hybrid Search RAG** system combining **BM25** sparse retrieval, **Chroma / pgvector** dense vector search, **Reciprocal Rank Fusion (RRF)**, **Cross-Encoder reranking**, a **FastAPI** service with an interactive evaluation dashboard, and reproducible **Recall@K & MRR benchmarks**.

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
    CE -->|Top K Reranked + Delta| API[FastAPI Service & Dashboard]
    CE -->|Grounded Citations| GEN[RAG Answer Synthesizer]
```

### Core Stack
- **Sparse Retrieval**: `rank-bm25` (`BM25Okapi` with Lucene-smoothed IDF and compound technical symbol preservation, e.g., `hnsw.ef_search`, `ERR_PGVEC_409`, `X-Signature-256`)
- **Dense Vector Store**: Dual backend via `VectorStore` protocol:
  - **ChromaDB** (`VECTOR_BACKEND=chroma`, zero-config persistent local HNSW cosine index)
  - **PostgreSQL + pgvector** (`VECTOR_BACKEND=pgvector`, HNSW index + `TSVECTOR` GIN index + JSONB metadata filtering via `docker-compose.yml` and `sql/init_pgvector.sql`)
- **Fusion**: Reciprocal Rank Fusion (`1 / (k + rank)`) and min-max normalized weighted linear fusion
- **Cross-Encoder Reranker**: `cross-encoder/ms-marco-MiniLM-L-6-v2` batched scoring over the fused candidate pool
- **API & Interactive UI**: FastAPI (`/search`, `/compare`, `/rag/answer`, `/ingest`, `/documents`, `/benchmarks`, `/health`) + built-in dark-mode Search Lab & Benchmark Dashboard at `/`

---

## Published Before-and-After Benchmarks

Evaluated across **24 engineering documents (85 chunks)** and **36 curated non-leaky queries** (`lexical`, `semantic`, and `precision_distractor` categories) using `BAAI/bge-small-en-v1.5` and `cross-encoder/ms-marco-MiniLM-L-6-v2` (`RRF k = 60`, `candidate_k = 25`):

![Retrieval Benchmark Chart](./benchmarks/benchmark_chart.svg)

| Retrieval Pipeline | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 | NDCG@10 | p50 Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 (Sparse Only) | 0.9167 | 0.9583 | 0.9583 | 0.9722 | 0.9722 | 0.9642 | 0.3 ms |
| Dense Bi-Encoder Only | 0.7778 | 0.9722 | 0.9722 | 0.9861 | 0.8935 | 0.9062 | 14.6 ms |
| Hybrid RRF (**Before Rerank**) | 0.8611 | 0.9444 | 0.9583 | 0.9722 | 0.9444 | 0.9336 | 13.6 ms |
| **Hybrid RRF + Cross-Encoder (After Rerank)** | **0.9167** | **0.9861** | **1.0000** | **1.0000** | **0.9861** | **0.9816** | **156.7 ms** |

### Key Takeaways (Before vs. After Cross-Encoder Reranking)
- **Recall@1**: `0.8611 → 0.9167` (**+0.0556 / +6.5%** vs. Hybrid RRF; **+13.9 pts** over Dense-only `0.7778`)
- **Recall@3**: `0.9444 → 0.9861` (**+0.0417 / +4.4%**)
- **Recall@5**: `0.9583 → 1.0000` (**+0.0417 / +4.4%**, achieving **100% Recall@5**)
- **MRR@10**: `0.9444 → 0.9861` (**+0.0417 / +4.4%** vs. Hybrid RRF; **+10.4%** vs. Dense-only `0.8935`)
- **NDCG@10**: `0.9336 → 0.9816` (**+0.0480 / +5.1%**)
- **Latency Tradeoff**: Cross-Encoder reranking adds `~143 ms` p50 CPU latency over Stage-1 Hybrid RRF (`13.6 ms → 156.7 ms`).

Full category breakdown and query-level rank transitions are published in [`benchmarks/BENCHMARK_REPORT.md`](./benchmarks/BENCHMARK_REPORT.md) and [`benchmarks/results.json`](./benchmarks/results.json).

---

## Quickstart

### 1. Install Dependencies
```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
```

### 2. Run the FastAPI Server & Interactive Dashboard
```bash
.venv/bin/uvicorn rag.api.app:app --reload --port 8000
```
Open [http://localhost:8000](http://localhost:8000) to use the **Search & Rerank Lab** (side-by-side Before vs. After rankings + grounded citations) and view the **Recall@K & MRR Benchmark Dashboard**.

On first startup with an empty index, the app automatically ingests the 24 markdown documents in `data/corpus/`.

### 3. Reproduce Benchmarks
```bash
.venv/bin/python -m rag.eval.run_benchmark
```
This runs all 4 retrieval pipelines (`bm25`, `dense`, `hybrid_rrf`, `hybrid_rerank`) and writes:
- `benchmarks/results.json`
- `benchmarks/BENCHMARK_REPORT.md`
- `benchmarks/benchmark_chart.svg`

### 4. Run with PostgreSQL + `pgvector` (Optional)
```bash
docker compose up -d postgres
VECTOR_BACKEND=pgvector DATABASE_URL=postgresql://rag:rag@localhost:5432/rag_db \
  .venv/bin/uvicorn rag.api.app:app --port 8000
```

### 5. Run Tests & Linter
```bash
.venv/bin/pytest -v
.venv/bin/ruff check src tests
```

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Interactive Search Lab & Benchmark Dashboard |
| `GET` | `/health` | Service status, backend type, and indexed document/chunk counts |
| `GET` | `/documents` | List all indexed documents |
| `POST` | `/ingest` | Chunk, embed, and index custom documents |
| `POST` | `/ingest/sample` | Re-index `data/corpus/` |
| `POST` | `/search` | Search using `bm25`, `dense`, `hybrid`, or `hybrid_rerank` |
| `POST` | `/compare` | Side-by-side Before Rerank (`hybrid_rrf`) vs. After Rerank (`hybrid_rerank`) |
| `POST` | `/rag/answer` | Grounded RAG answer with inline `[1]` citations and latency trace |
| `GET` | `/benchmarks` | Published JSON metrics from `benchmarks/results.json` |
