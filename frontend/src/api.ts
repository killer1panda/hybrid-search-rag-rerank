import type {
  BenchmarkReport,
  CompareResponse,
  CorpusProjection3D,
  DeleteDocumentResponse,
  DocumentDetail,
  DocumentSummary,
  FusionMethod,
  HealthResponse,
  IngestResponse,
  MetricsJson,
  QueryHistoryItem,
  RagAnswerResponse,
  RetrievalMode,
  SearchResponse,
} from "./types";

async function requestJson<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(url, options);
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      if (body?.detail) detail = String(body.detail);
    } catch {
      // ignore non-JSON error body
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => requestJson<HealthResponse>("/health"),
  categories: () => requestJson<Record<string, number>>("/categories"),
  documents: () => requestJson<DocumentSummary[]>("/documents"),
  documentDetail: (docId: string) =>
    requestJson<DocumentDetail>(`/documents/${encodeURIComponent(docId)}`),
  rawDocument: async (docId: string) => {
    const res = await fetch(`/documents/${encodeURIComponent(docId)}/raw`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return res.text();
  },
  deleteDocument: (docId: string) =>
    requestJson<DeleteDocumentResponse>(`/documents/${encodeURIComponent(docId)}`, {
      method: "DELETE",
    }),

  benchmarks: () => requestJson<BenchmarkReport>("/benchmarks"),
  runBenchmarks: (candidateK = 25) =>
    requestJson<BenchmarkReport>(`/benchmarks/run?candidate_k=${candidateK}`, {
      method: "POST",
    }),

  history: (limit = 12) => requestJson<QueryHistoryItem[]>(`/history?limit=${limit}`),
  clearHistory: () => requestJson<{ status: string }>("/history", { method: "DELETE" }),
  metricsJson: () => requestJson<MetricsJson>("/metrics/json"),
  corpusProjection: (query?: string) =>
    requestJson<CorpusProjection3D>(
      query && query.trim()
        ? `/corpus/projection?query=${encodeURIComponent(query.trim())}`
        : "/corpus/projection"
    ),

  search: (params: {
    query: string;
    mode: RetrievalMode;
    fusion: FusionMethod;
    top_k: number;
    candidate_k: number;
    dense_weight: number;
    bm25_weight: number;
    rrf_k: number;
    deduplicate: boolean;
    expand_neighbors: boolean;
    filters: Record<string, string> | null;
  }) =>
    requestJson<SearchResponse>("/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
    }),

  compare: (params: {
    query: string;
    fusion: FusionMethod;
    top_k: number;
    candidate_k: number;
    dense_weight: number;
    bm25_weight: number;
    rrf_k: number;
    deduplicate: boolean;
    expand_neighbors: boolean;
    filters: Record<string, string> | null;
  }) =>
    requestJson<CompareResponse>("/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
    }),

  answer: (params: {
    query: string;
    top_k: number;
    mode: RetrievalMode;
    deduplicate: boolean;
    expand_neighbors: boolean;
    filters: Record<string, string> | null;
  }) =>
    requestJson<RagAnswerResponse>("/rag/answer", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
    }),

  ingestDocument: (doc: {
    doc_id?: string;
    title: string;
    category: string;
    source: string;
    content: string;
    chunk_size?: number;
    chunk_overlap?: number;
  }) => {
    const { chunk_size, chunk_overlap, ...rest } = doc;
    return requestJson<IngestResponse>("/ingest", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        documents: [rest],
        replace_existing: true,
        skip_unchanged: false,
        chunk_size,
        chunk_overlap,
      }),
    });
  },

  ingestFile: async (file: File, title?: string, category = "uploaded") => {
    const form = new FormData();
    form.append("file", file);
    if (title?.trim()) form.append("title", title.trim());
    form.append("category", category.trim() || "uploaded");
    return requestJson<IngestResponse>("/ingest/file", {
      method: "POST",
      body: form,
    });
  },

  ingestUrl: (params: {
    url: string;
    title?: string;
    category: string;
    chunk_size?: number;
    chunk_overlap?: number;
  }) =>
    requestJson<IngestResponse>("/ingest/url", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
    }),

  reingestSample: () => requestJson<IngestResponse>("/ingest/sample", { method: "POST" }),
};
