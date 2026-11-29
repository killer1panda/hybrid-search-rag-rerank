export type RetrievalMode = "bm25" | "dense" | "hybrid" | "hybrid_rerank";
export type FusionMethod = "rrf" | "weighted";

export interface HealthResponse {
  status: string;
  vector_backend: string;
  indexed_chunks: number;
  indexed_documents: number;
  embedding_model: string;
  cross_encoder_model: string;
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

export interface CompareResponse {
  query: string;
  before_rerank: ScoredChunk[];
  after_rerank: ScoredChunk[];
  promoted_chunks: string[];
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
  citations: Citation[];
  retrieved_chunks: ScoredChunk[];
  timings: StageTimings;
}

export interface ModeMetrics {
  "recall@1": number;
  "recall@3": number;
  "recall@5": number;
  "recall@10": number;
  "hit_rate@1": number;
  "hit_rate@5": number;
  "mrr@10": number;
  "ndcg@10": number;
  p50_latency_ms: number;
  p95_latency_ms: number;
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
  modes: Record<"bm25" | "dense" | "hybrid_rrf" | "hybrid_rerank", ModeMetrics>;
  reranker_delta_vs_hybrid: Record<string, number>;
  rank_transitions: RankTransition[];
}

export interface IngestResponse {
  documents_processed: number;
  chunks_indexed: number;
  doc_ids: string[];
  elapsed_ms: number;
}
