export type RetrievalMode = "bm25" | "dense" | "hybrid" | "hybrid_rerank";
export type FusionMethod = "rrf" | "weighted";

export interface HealthResponse {
  status: string;
  vector_backend: string;
  indexed_chunks: number;
  vector_chunks: number;
  indexed_documents: number;
  index_in_sync: boolean;
  embedding_model: string;
  cross_encoder_model: string;
  vocab_size: number;
  cache_hit_rate: number;
  uptime_seconds: number;
}

export interface DocumentSummary {
  doc_id: string;
  title: string;
  category: string;
  source: string;
  chunk_count: number;
}

export interface DocumentChunkDetail {
  chunk_id: string;
  doc_id: string;
  title: string;
  section: string;
  content: string;
  chunk_index: number;
  metadata: Record<string, unknown>;
}

export interface DocumentDetail extends DocumentSummary {
  chunks: DocumentChunkDetail[];
}

export interface ScoredChunk {
  chunk_id: string;
  doc_id: string;
  title: string;
  section: string;
  content: string;
  metadata: Record<string, unknown>;
  score: number;
  rank: number;
  bm25_rank: number | null;
  bm25_score: number | null;
  dense_rank: number | null;
  dense_score: number | null;
  fusion_rank: number | null;
  fusion_score: number | null;
  rerank_score: number | null;
  rerank_prob: number | null;
  rank_delta: number | null;
}

export interface StageTimings {
  bm25_ms: number;
  dense_ms: number;
  fusion_ms: number;
  rerank_ms: number;
  generation_ms: number;
  total_ms: number;
}

export interface SearchResponse {
  query: string;
  mode: RetrievalMode;
  fusion: FusionMethod;
  total_candidates_considered: number;
  cache_hit: boolean;
  results: ScoredChunk[];
  timings: StageTimings;
}

export interface CompareResponse {
  query: string;
  before_rerank: ScoredChunk[];
  after_rerank: ScoredChunk[];
  promoted_chunks: string[];
  cache_hit: boolean;
  timings: StageTimings;
}

export interface Citation {
  citation_index: number;
  chunk_id: string;
  doc_id: string;
  title: string;
  section: string;
  score: number;
}

export interface RagAnswerResponse {
  query: string;
  answer: string;
  generator_backend: string;
  abstained: boolean;
  verified_citations: number[];
  context_preview: string[];
  citations: Citation[];
  retrieved_chunks: ScoredChunk[];
  timings: StageTimings;
}

export interface MissedQueryCase {
  query_id: string;
  category: string;
  query: string;
  expected: string[];
  got_top5: string[];
}

export interface ModeMetrics {
  "recall@1": number;
  "recall@3": number;
  "recall@5": number;
  "recall@10": number;
  "precision@1": number;
  "precision@3": number;
  "precision@5": number;
  "hit_rate@1": number;
  "hit_rate@5": number;
  "mrr@10": number;
  "map@10": number;
  "ndcg@10": number;
  mean_latency_ms: number;
  p50_latency_ms: number;
  p95_latency_ms: number;
  p99_latency_ms: number;
  missed_at_5: MissedQueryCase[];
  category_breakdown: Record<string, Record<string, number>>;
}

export interface RankTransition {
  query_id: string;
  category: string;
  query: string;
  before_rank: number | null;
  after_rank: number | null;
  rank_improvement: number;
}

export interface WeightSweepEntry {
  dense_weight: number;
  bm25_weight: number;
  "recall@1": number;
  "recall@5": number;
  "mrr@10": number;
  "ndcg@10": number;
}

export interface BenchmarkReport {
  metadata: {
    timestamp_utc: string;
    num_documents: number;
    num_chunks: number;
    num_queries: number;
    embedding_model: string;
    cross_encoder_model: string;
    vector_backend: string;
    rrf_k: number;
    dense_weight: number;
    bm25_weight: number;
    candidate_k: number;
  };
  modes: Record<
    "bm25" | "dense" | "hybrid_rrf" | "hybrid_weighted" | "hybrid_rerank",
    ModeMetrics
  >;
  reranker_delta_vs_hybrid: Record<string, number>;
  win_tie_loss_vs_hybrid: { wins: number; ties: number; losses: number };
  rank_transitions: RankTransition[];
  weight_sweep?: WeightSweepEntry[];
}

export interface IngestResponse {
  documents_processed: number;
  documents_skipped: number;
  chunks_indexed: number;
  doc_ids: list_or_string_array;
  elapsed_ms: number;
}

type list_or_string_array = string[];

export interface DeleteDocumentResponse {
  doc_id: string;
  chunks_removed: number;
  status: string;
}

export interface QueryHistoryItem {
  timestamp_utc: string;
  endpoint: string;
  query: string;
  mode: string;
  top_chunk_id: string | null;
  total_ms: number;
  cache_hit: boolean;
}

export interface MetricsJson {
  uptime_seconds: number;
  total_http_requests: number;
  retrieval_calls_by_mode: Record<string, number>;
  cache: {
    entries: number;
    hits: number;
    misses: number;
    hit_rate: number;
  };
  index: Record<string, unknown>;
}

export interface ProjectionPoint3D {
  chunk_id: string;
  doc_id: string;
  title: string;
  section: string;
  category: string;
  x: number;
  y: number;
  z: number;
}

export interface CorpusProjection3D {
  points: ProjectionPoint3D[];
  query_point: { x: number; y: number; z: number } | null;
  explained_variance_ratio: [number, number, number];
}
