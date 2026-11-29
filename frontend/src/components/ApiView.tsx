import { useState } from "react";
import { Check, Code, Copy, TerminalWindow } from "@phosphor-icons/react";
import type { FusionMethod, HealthResponse } from "../types";

export function ApiView({
  health,
  lastParams,
}: {
  health: HealthResponse | null;
  lastParams: {
    query: string;
    fusion: FusionMethod;
    topK: number;
    candidateK: number;
    denseWeight: number;
    category: string;
  };
}) {
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  const payloadObj: Record<string, unknown> = {
    query: lastParams.query,
    fusion: lastParams.fusion,
    top_k: lastParams.topK,
    candidate_k: lastParams.candidateK,
    dense_weight: lastParams.denseWeight,
    bm25_weight: Number((1 - lastParams.denseWeight).toFixed(2)),
  };
  if (lastParams.category) {
    payloadObj.filters = { category: lastParams.category };
  }

  const curlSnippet = `curl -s -X POST http://127.0.0.1:8000/compare \\
  -H "Content-Type: application/json" \\
  -d '${JSON.stringify(payloadObj, null, 2)}'`;

  const pythonSnippet = `import httpx

resp = httpx.post(
    "http://127.0.0.1:8000/compare",
    json=${JSON.stringify(payloadObj, null, 4)},
)
data = resp.json()
for item in data["after_rerank"]:
    print(f"#{item['rank']} ({item['rank_delta']:+d}) {item['chunk_id']} -> {item['score']:.4f}")`;

  const copyText = (key: string, text: string) => {
    void navigator.clipboard.writeText(text);
    setCopiedKey(key);
    setTimeout(() => setCopiedKey(null), 1800);
  };

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      <section className="space-y-4 rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-5 lg:col-span-5">
        <div className="border-b border-[var(--border-hairline)] pb-3">
          <h2 className="text-base font-semibold text-[var(--text-primary)]">
            Runtime Architecture &amp; Endpoints
          </h2>
          <p className="text-xs text-[var(--text-muted)]">
            Live backend telemetry synced from /health
          </p>
        </div>

        <dl className="divide-y divide-[var(--border-hairline)] text-xs">
          <div className="flex justify-between py-2.5">
            <dt className="text-[var(--text-muted)]">Vector Store Backend</dt>
            <dd className="font-mono font-semibold text-emerald-400">
              {health?.vector_backend ?? "chroma"}
            </dd>
          </div>
          <div className="flex justify-between py-2.5">
            <dt className="text-[var(--text-muted)]">Bi-Encoder Model</dt>
            <dd className="font-mono text-[var(--text-primary)]">
              {health?.embedding_model ?? "BAAI/bge-small-en-v1.5"}
            </dd>
          </div>
          <div className="flex justify-between py-2.5">
            <dt className="text-[var(--text-muted)]">Cross-Encoder Reranker</dt>
            <dd className="font-mono text-[var(--text-primary)]">
              {health?.cross_encoder_model ?? "cross-encoder/ms-marco-MiniLM-L-6-v2"}
            </dd>
          </div>
          <div className="flex justify-between py-2.5">
            <dt className="text-[var(--text-muted)]">Indexed Corpus</dt>
            <dd className="font-mono text-[var(--text-primary)]">
              {health?.indexed_documents ?? 0} docs / {health?.indexed_chunks ?? 0} chunks
            </dd>
          </div>
        </dl>

        <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-elevated)] p-3.5 text-xs">
          <div className="font-semibold text-[var(--text-primary)]">REST Routes</div>
          <ul className="mt-2 space-y-1.5 font-mono text-[11px] text-[var(--text-secondary)]">
            <li>POST /search — bm25 | dense | hybrid | hybrid_rerank</li>
            <li>POST /compare — side-by-side before vs. after reranking</li>
            <li>POST /rag/answer — citation-grounded RAG synthesis</li>
            <li>POST /ingest — chunk, embed, and upsert documents</li>
            <li>GET  /benchmarks — published Recall@K &amp; MRR JSON</li>
            <li>GET  /docs — interactive OpenAPI Swagger UI</li>
          </ul>
        </div>
      </section>

      <section className="space-y-4 lg:col-span-7">
        {[
          { key: "curl", title: "cURL Request (Current Query & Weights)", icon: TerminalWindow, code: curlSnippet },
          { key: "python", title: "Python Client (httpx)", icon: Code, code: pythonSnippet },
        ].map(({ key, title, icon: Icon, code }) => (
          <div
            key={key}
            className="rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-5"
          >
            <div className="mb-3 flex items-center justify-between">
              <span className="inline-flex items-center gap-2 text-sm font-semibold text-[var(--text-primary)]">
                <Icon size={16} className="text-emerald-400" />
                {title}
              </span>
              <button
                type="button"
                onClick={() => copyText(key, code)}
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-elevated)] px-2.5 py-1 font-mono text-xs text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              >
                {copiedKey === key ? (
                  <>
                    <Check size={13} className="text-emerald-400" /> Copied
                  </>
                ) : (
                  <>
                    <Copy size={13} /> Copy
                  </>
                )}
              </button>
            </div>
            <pre className="overflow-x-auto rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-canvas)] p-3.5 font-mono text-xs leading-relaxed text-[var(--text-secondary)]">
              <code>{code}</code>
            </pre>
          </div>
        ))}
      </section>
    </div>
  );
}
