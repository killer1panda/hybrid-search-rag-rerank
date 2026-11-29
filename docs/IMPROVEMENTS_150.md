# 150 Engineering Improvements Implemented

A structured log of 150 concrete improvements implemented across retrieval, storage, FastAPI security & observability, evaluation, the `RerankLab` React SaaS UI, DevOps/CI, and testing.

## A. Retrieval, Chunking & Ranking Engine (1–25)
1. Neighbor chunk context window expansion (`HybridRAGPipeline._postprocess_results`, `BM25Index.get_neighbor_chunks`)
2. Jaccard token-overlap chunk deduplication (`assemble_context`, `jaccard_similarity`)
3. Query whitespace normalization & blank-query guard (`SearchRequest._clean_query`, `RagAnswerRequest._clean_query`)
4. Configurable BM25 parameters `k1` and `b` (`Settings.bm25_k1`, `Settings.bm25_b`, `BM25Index`)
5. Title and section field boosting in BM25 (`BM25Index._chunk_tokens`, `title_boost`, `section_boost`)
6. Case-insensitive and list-membership metadata filters (`matches_filters`)
7. Cross-Encoder confidence abstention threshold (`Settings.rerank_abstention_threshold`, `GroundedAnswerGenerator.generate`)
8. Runtime-tunable `rrf_k` parameter in `/search`, `/compare`, and UI (`SearchRequest.rrf_k`)
9. Sigmoid probability calibration `rerank_prob` on logits (`sigmoid_probability`, `ScoredChunk.rerank_prob`)
10. Document deletion across both indexes (`HybridRAGPipeline.delete_document`, `DELETE /documents/{doc_id}`)
11. Incremental SHA-256 skip-unchanged document ingestion (`compute_content_hash`, `IngestRequest.skip_unchanged`)
12. Per-request `chunk_size` and `chunk_overlap` overrides (`IngestRequest`, `IngestUrlRequest`)
13. Markdown fenced code-block preservation in chunker (`_CODE_FENCE_RE`, `_split_by_headers`, `_recursive_split`)
14. Quoted exact-phrase boost in BM25 (`_QUOTED_PHRASE_RE`, `BM25Index.search`)
15. Per-document diversity cap during context assembly (`max_chunks_per_doc`, `assemble_context`)
16. Configurable `RetrievalMode` inside `/rag/answer` (`RagAnswerRequest.mode`)
17. Strict character budget truncation in context assembly (`max_context_chars`)
18. Post-generation citation verification (`verify_citations`, `RagAnswerResponse.verified_citations`)
19. XML `<context><passage>` wrapping against indirect prompt injection (`format_xml_context`)
20. Configurable `rerank_top_n` candidate pool cap (`SearchRequest.rerank_top_n`)
21. Deterministic tie-breaking on `chunk_id` in BM25, fusion, and reranking (`BM25Index.search`, `fuse_results`, `CrossEncoderReranker`)
22. Batched embedding inference (`batch_size=32` in `HybridRAGPipeline.ingest_documents`)
23. Index clear operation exposed cleanly (`POST /index/clear`, `HybridRAGPipeline.clear`)
24. `ingested_at` UTC timestamp recorded in chunk metadata (`chunk_document`)
25. Full XML context preview returned in QA responses (`RagAnswerResponse.context_preview`)

## B. Vector Stores, Persistence & PgVector Parity (26–45)
26. PgVector batch `executemany` upsert inside bounded transactions (`PgVectorStore.upsert`)
27. PgVector native `TSVECTOR` full-text search fallback (`PgVectorStore.search_fts`)
28. PgVector transaction-local `SET LOCAL hnsw.ef_search` tuning (`PgVectorStore.search`)
29. PgVector `SET LOCAL hnsw.iterative_scan = relaxed_order` for filtered ANN queries (`PgVectorStore.search`)
30. Embedding dimension validation guard raising `ERR_PGVEC_409` (`_validate_dimensions`)
31. ChromaDB batched upsert (`batch_size=500` in `ChromaVectorStore.upsert`)
32. Thread-safe `threading.RLock()` around ChromaDB reads/writes/clears (`ChromaVectorStore`)
33. Crash-safe atomic BM25 persistence via `tempfile.mkstemp` + `os.replace` (`BM25Index.save`)
34. Versioned BM25 persistence payload (`version: 2`) with v1 backward compatibility (`BM25Index.load`)
35. Vector vs. BM25 chunk count reconciliation (`HybridRAGPipeline.stats`)
36. Index sync drift detection (`index_in_sync`, `HealthResponse.status = "degraded"` on mismatch)
37. Clean cache invalidation on sample re-index (`ingest_sample_corpus`)
38. Category inventory aggregation (`BM25Index.get_categories`, `GET /categories`)
39. Multi-format `.md`, `.txt`, and `.json` corpus loader (`load_corpus_directory`)
40. Per-batch `SET LOCAL statement_timeout = '15s'` safety in PgVector (`PgVectorStore.upsert`)
41. Deep health check mode probing live BM25 execution (`GET /health?deep=true`)
42. Category functional B-tree index in SQL schema (`sql/init_pgvector.sql`)
43. Safe JSON serialization with `default=str` for nested metadata (`PgVectorStore.upsert`)
44. Pre-upsert stale chunk cleanup on `replace_existing=True` (`HybridRAGPipeline.ingest_documents`)
45. Sparse corpus diagnostics (`BM25Index.get_stats`: `vocab_size`, `total_tokens`, `avg_chunk_tokens`)

## C. FastAPI Backend, Security & Observability (46–70)
46. `X-Request-ID` propagation & response header middleware (`observability_and_guard_middleware`)
47. Structured JSON request logging (`rag.api` logger in `src/rag/api/app.py`)
48. PII redaction scrubbing emails, Bearer tokens, and API keys from logs (`redact_pii`)
49. Unified JSON error envelopes for `HTTPException` and `ValueError` (`src/rag/api/app.py`)
50. Prometheus exposition endpoint `GET /metrics` and JSON telemetry `GET /metrics/json` (`MetricsRegistry`)
51. Bounded query audit history ring buffer (`QueryHistoryBuffer`, `GET /history`, `DELETE /history`)
52. Streaming multipart file ingestion `POST /ingest/file` in 64 KiB chunks with 5 MiB limit (`routes.py`)
53. SSRF-hardened URL ingestion `POST /ingest/url` blocking private, loopback, and metadata IPs (`validate_safe_url`)
54. Configurable CORS origin allowlist (`Settings.cors_origins`)
55. Constant-time API token auth dependency on mutating endpoints (`verify_api_token`)
56. Per-client sliding-window rate limiter returning `429` + `Retry-After` (`SlidingWindowRateLimiter`)
57. Security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`)
58. `GZipMiddleware` response compression for JSON & static assets
59. Thread-safe TTL + LRU query cache (`QueryLRUCache`, `cache_hit` telemetry, invalidation on write)
60. Live benchmark execution endpoint (`POST /benchmarks/run`)
61. Input whitespace validation across Pydantic schemas (`DocumentInput`, `SearchRequest`, `RagAnswerRequest`)
62. Extended `/health` with uptime, cache hit rate, vector count, and vocab size (`HealthResponse`)
63. `HEAD /health` support for Docker/Kubernetes readiness probes
64. Reconstructed Markdown raw document export (`GET /documents/{doc_id}/raw`)
65. Category counts endpoint (`GET /categories`)
66. Ordered chunk inspection endpoint (`GET /documents/{doc_id}`)
67. `X-Process-Time-Ms` latency header on every response
68. Immutable `Cache-Control` headers on hashed `/assets/*` bundles
69. Graceful shutdown logging in FastAPI `lifespan`
70. Startup model warmup toggle (`create_app(..., warmup_models=True)`) eliminating first-query cold starts

## D. Evaluation, Benchmarking & Ablations (71–90)
71. Mean Average Precision (`average_precision_at_k` / `MAP@10` in `metrics.py`)
72. `HitRate@3`, `HitRate@10`, `Precision@1`, `Precision@3`, `Precision@5` tracking
73. 95% bootstrap confidence intervals (`bootstrap_ci`) for `Recall@1` and `MRR@10`
74. Paired win / tie / loss counter (`win_tie_loss`) comparing Cross-Encoder vs. Hybrid RRF
75. 5-pipeline evaluation (`bm25`, `dense`, `hybrid_rrf`, `hybrid_weighted`, `hybrid_rerank`)
76. Stage-1 weight sensitivity sweep (`--sweep-weights`, `run_weight_sweep`)
77. CI regression gate CLI flags (`--min-recall5`, `--min-mrr10`, `check_regression_gates`)
78. Failure case tracking (`missed_at_5`) surfaced in `results.json`
79. Full latency distribution (`mean`, `p50`, `p95`, `p99`) per pipeline
80. Per-category query counts (`num_queries`) in `category_breakdown`
81. Ground-truth chunk ID validation before running eval (`validate_golden_queries`)
82. Configurable `--top-k` CLI evaluation cutoff
83. Updated 5-series SVG bar chart (`benchmarks/benchmark_chart.svg`)
84. Updated Markdown benchmark report with MAP@10 & Win/Tie/Loss (`benchmarks/BENCHMARK_REPORT.md`)
85. Title & section BM25 boosting validated on real benchmark (+8.34 pts Recall@1 gain for reranker over RRF)
86. Per-query `first_relevant_rank` transition table sorted by improvement
87. Non-zero exit code (`sys.exit(2)`) on benchmark regression gate failure
88. Reproducible CLI command integrated into `Makefile` (`make benchmark`)
89. Unit tests for `MAP@10`, `bootstrap_ci`, `win_tie_loss`, and regression gates (`tests/test_metrics.py`)
90. Published refreshed `benchmarks/results.json` from real model execution

## E. RerankLab SaaS Frontend & Accessibility (91–130)
91. Confidence abstention warning banner when Cross-Encoder confidence is low (`SearchWorkbench.tsx`)
92. Calibrated confidence percentage badge (`rerank_prob`) on reranked cards
93. Safe React keyword highlighting (`<mark>`) of matched query terms (`RichText.tsx`)
94. 5-way mode switcher (`Diff`, `BM25`, `Dense`, `RRF`, `Rerank`) in Search Lab
95. Interactive `RRF k` slider (`10–120`) in Tuning drawer
96. `Deduplicate overlap` and `Expand neighbors` checkboxes in Tuning drawer
97. Recent query history chips synced with `/history`
98. Inline query clear (`×`) button inside search box
99. One-click copy chunk content & copy chunk ID buttons with toast confirmation
100. Export retrieval trace as JSON (`Trace JSON` download button)
101. Dynamic category dropdown populated from `GET /categories` with document counts
102. Cache hit (`CACHE HIT`) badge in latency waterfall bar
103. Verified citation count badge & collapsible XML `<context>` viewer in Grounded Synthesis
104. Live `Re-run Eval` button in `BenchmarksView` (`POST /benchmarks/run`)
105. Win / Tie / Loss summary badge (`4W / 32T / 0L`) & `MAP@10` KPI card in `BenchmarksView`
106. 5-pipeline grouped bar chart & ablation table in `BenchmarksView`
107. Missed@5 failure count indicator & Stage-1 weight sweep grid in `BenchmarksView`
108. Export benchmark metrics as CSV (`CSV` download button)
109. Inline Delete Document with 2-step confirmation in `CorpusView`
110. Public URL ingestion tab (`POST /ingest/url`) with SSRF policy notice in `CorpusView`
111. Multipart `.md`/`.txt` file upload tab (`POST /ingest/file`) in `CorpusView`
112. Custom `chunk_size` & `chunk_overlap` inputs in `CorpusView`
113. Interactive category filter chips with counts in `CorpusView`
114. Column sorting (`Document`, `Category`, `Chunks`) in `CorpusView`
115. `Query Doc` action inside `DocumentInspectorDrawer` jumping directly to Search Lab
116. In-document chunk filter input inside `DocumentInspectorDrawer`
117. `Copy MD` button using `GET /documents/{doc_id}/raw` inside `DocumentInspectorDrawer`
118. Live `/metrics/json` telemetry & cache hit-rate panel inside `ApiView`
119. TypeScript `fetch` SDK tab alongside cURL & Python in `ApiView`
120. Keyboard shortcuts popover (`?` key & header icon)
121. Numeric `1–4` tab-switching hotkeys
122. Persistent dark/light theme stored in `localStorage` with `prefers-color-scheme` fallback
123. Accessible toast notification banner (`role="status"`, `aria-live="polite"`)
124. Focus management on `DocumentInspectorDrawer` open and `Esc` close
125. WCAG AA light & dark contrast refinements (`text-emerald-700 dark:text-emerald-400`, `text-sky-700 dark:text-sky-400`)
126. Explicit `id` and `name` attributes on all form controls (0 browser console issues)
127. Empty-state quick filter reset actions in Search Lab & Corpus
128. Proportional skeleton loaders across Search Lab, Benchmarks, Corpus, and Drawer
129. Footer bar with `/docs`, `/metrics`, and GitHub repository links
130. Hover rank-connection highlight synchronizing Stage-1 and Stage-2 cards

## F. DevOps, CI/CD, Documentation & Testing (131–150)
131. Multi-stage production `Dockerfile` (Node 22 UI build + Python 3.11 runtime)
132. `.dockerignore` excluding virtualenvs, caches, and `node_modules`
133. GitHub Actions CI workflow (`.github/workflows/ci.yml`) for `ruff`, `pytest`, and Vite build
134. Developer `Makefile` (`install`, `dev`, `build-ui`, `test`, `lint`, `benchmark`, `docker-up`)
135. `python-multipart` declared cleanly in `pyproject.toml`
136. Parametrized SSRF unit tests blocking private/metadata/loopback URLs (`tests/test_security_and_cache.py`)
137. Unit tests for PII redaction, sliding-window rate limiting, and LRU/TTL cache (`tests/test_security_and_cache.py`)
138. Integration tests for `401` Bearer auth & `429` + `Retry-After` rate limiting (`tests/test_api.py`)
139. Unit tests for code-fence preservation in chunking (`tests/test_advanced_retrieval.py`)
140. Unit tests for incremental SHA-256 skip-unchanged ingestion & deletion (`tests/test_advanced_retrieval.py`)
141. Unit tests for `PgVectorStore` filter SQL & mocked batch `executemany` upsert (`tests/test_advanced_retrieval.py`)
142. Unit tests for BM25 phrase boost, list filters, and `get_stats()` (`tests/test_advanced_retrieval.py`)
143. Unit tests for context deduplication, XML wrapping, and citation verification (`tests/test_advanced_retrieval.py`)
144. Unit tests for `sigmoid_probability` and abstention confidence gate (`tests/test_advanced_retrieval.py`)
145. Unit tests for `DELETE /documents/{doc_id}`, `/ingest/file`, `/ingest/url`, `/categories`, `/history`, `/metrics` (`tests/test_api.py`)
146. Updated `.env.example` documenting all 30+ configuration knobs
147. Updated `sql/init_pgvector.sql` with category expression index
148. Published this 150-item engineering changelog (`docs/IMPROVEMENTS_150.md`)
149. Updated `README.md` with 5-pipeline benchmarks, CI instructions, and architecture summary
150. End-to-end verification (`pytest`, `ruff`, `tsc -b && vite build`, live Chrome inspection) & GitHub push
