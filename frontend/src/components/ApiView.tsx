import { useEffect, useState } from "react";
import { Check, Code, Copy, Pulse, TerminalWindow } from "@phosphor-icons/react";
import { api } from "../api";
import type { FusionMethod, HealthResponse, MetricsJson } from "../types";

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
  const [sdkTab, setSdkTab] = useState<"curl" | "python" | "typescript">("curl");
  const [metrics, setMetrics] = useState<MetricsJson | null>(null);

  useEffect(() => {
    api
      .metricsJson()
      .then(setMetrics)
      .catch(() => setMetrics(null));
  }, []);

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

  const tsSnippet = `const res = await fetch("http://127.0.0.1:8000/compare", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(${JSON.stringify(payloadObj, null, 2)}),
});
const { after_rerank, timings } = await res.json();`;

  const activeSnippet =
    sdkTab === "curl" ? curlSnippet : sdkTab === "python" ? pythonSnippet : tsSnippet;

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
            Runtime Architecture &amp; Telemetry
          </h2>
          <p className="text-xs text-[var(--text-muted)]">
            Live backend telemetry synced from /health and /metrics/json
          </p>
        </div>

        <dl className="divide-y divide-[var(--border-hairline)] text-xs">
          <div className="flex justify-between py-2.5">
            <dt className="text-[var(--text-muted)]">Vector Store Backend</dt>
            <dd className="font-mono font-semibold text-emerald-700 dark:text-emerald-400">
              {health?.vector_backend ?? "chroma"} ({health?.index_in_sync ? "in sync" : "desynced"})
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
              {health?.indexed_documents ?? 0} docs · {health?.indexed_chunks ?? 0} chunks ·{" "}
              {health?.vocab_size ?? 0} terms
            </dd>
          </div>
          <div className="flex justify-between py-2.5">
            <dt className="text-[var(--text-muted)]">Query Cache</dt>
            <dd className="font-mono text-[var(--text-primary)]">
              {metrics ? `${(metrics.cache.hit_rate * 100).toFixed(1)}% hit (${metrics.cache.entries} cached)` : "—"}
            </dd>
          </div>
          <div className="flex justify-between py-2.5">
            <dt className="text-[var(--text-muted)]">Requests &amp; Uptime</dt>
            <dd className="font-mono text-[var(--text-primary)]">
              {metrics ? `${metrics.total_http_requests} reqs · ${metrics.uptime_seconds.toFixed(0)}s` : "—"}
            </dd>
          </div>
        </dl>

        <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-elevated)] p-3.5 text-xs">
          <div className="flex items-center gap-1.5 font-semibold text-[var(--text-primary)]">
            <Pulse size={14} className="text-emerald-600 dark:text-emerald-400" />
            REST Endpoints
          </div>
          <ul className="mt-2 space-y-1.5 font-mono text-[11px] text-[var(--text-secondary)]">
            <li>POST /search — bm25 | dense | hybrid | hybrid_rerank</li>
            <li>POST /compare — before vs. after Cross-Encoder diff</li>
            <li>POST /rag/answer — citation-grounded synthesis</li>
            <li>POST /ingest, /ingest/file, /ingest/url — SSRF-safe ingestion</li>
            <li>GET  /documents, /documents/&#123;id&#125;, DELETE /documents/&#123;id&#125;</li>
            <li>GET  /benchmarks, POST /benchmarks/run — live eval</li>
            <li>GET  /metrics — Prometheus exposition telemetry</li>
          </ul>
        </div>
      </section>

      <section className="rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-5 lg:col-span-7">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-1 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-elevated)] p-1 font-mono text-xs">
            {(
              [
                ["curl", "cURL", TerminalWindow],
                ["python", "Python", Code],
                ["typescript", "TypeScript", Code],
              ] as const
            ).map(([key, label, Icon]) => (
              <button
                key={key}
                type="button"
                onClick={() => setSdkTab(key)}
                className={`inline-flex cursor-pointer items-center gap-1.5 rounded-lg px-3 py-1.5 font-medium transition ${
                  sdkTab === key
                    ? "bg-emerald-500 text-zinc-950"
                    : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                <Icon size={14} />
                {label}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={() => copyText(sdkTab, activeSnippet)}
            className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-elevated)] px-3 py-1.5 font-mono text-xs text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
          >
            {copiedKey === sdkTab ? (
              <>
                <Check size={13} className="text-emerald-600 dark:text-emerald-400" /> Copied
              </>
            ) : (
              <>
                <Copy size={13} /> Copy
              </>
            )}
          </button>
        </div>

        <pre className="overflow-x-auto rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-canvas)] p-4 font-mono text-xs leading-relaxed text-[var(--text-secondary)]">
          <code>{activeSnippet}</code>
        </pre>
      </section>
    </div>
  );
}
