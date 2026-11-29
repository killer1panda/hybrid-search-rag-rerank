import type {
  BenchmarkReport,
  CompareResponse,
  DocumentDetail,
  DocumentSummary,
  FusionMethod,
  HealthResponse,
  IngestResponse,
  RagAnswerResponse,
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
  documents: () => requestJson<DocumentSummary[]>("/documents"),
  documentDetail: (docId: string) =>
    requestJson<DocumentDetail>(`/documents/${encodeURIComponent(docId)}`),
  benchmarks: () => requestJson<BenchmarkReport>("/benchmarks"),

  compare: (params: {
    query: string;
    fusion: FusionMethod;
    top_k: number;
    candidate_k: number;
    dense_weight: number;
    bm25_weight: number;
    rrf_k: number;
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
    filters: Record<string, string> | null;
  }) =>
    requestJson<RagAnswerResponse>("/rag/answer", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...params, mode: "hybrid_rerank" }),
    }),

  ingestDocument: (doc: {
    doc_id?: string;
    title: string;
    category: string;
    source: string;
    content: string;
  }) =>
    requestJson<IngestResponse>("/ingest", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ documents: [doc], replace_existing: true }),
    }),

  reingestSample: () =>
    requestJson<IngestResponse>("/ingest/sample", { method: "POST" }),
};
