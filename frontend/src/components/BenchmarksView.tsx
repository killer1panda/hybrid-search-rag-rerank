import { useEffect, useState } from "react";
import {
  ArrowUpRight,
  ChartBar,
  Clock,
  DownloadSimple,
  Play,
  TrendUp,
  WarningCircle,
} from "@phosphor-icons/react";
import { api } from "../api";
import type { BenchmarkReport } from "../types";

const PIPELINE_SERIES = [
  { key: "bm25", label: "BM25 (Sparse)", color: "#71717a" },
  { key: "dense", label: "Dense Bi-Encoder", color: "#38bdf8" },
  { key: "hybrid_rrf", label: "Hybrid RRF (Before)", color: "#f59e0b" },
  { key: "hybrid_weighted", label: "Hybrid Weighted", color: "#a78bfa" },
  { key: "hybrid_rerank", label: "Hybrid + Cross-Encoder (After)", color: "#10b981" },
] as const;

const METRIC_GROUPS = [
  { key: "recall@1", label: "Recall@1" },
  { key: "recall@3", label: "Recall@3" },
  { key: "recall@5", label: "Recall@5" },
  { key: "mrr@10", label: "MRR@10" },
  { key: "map@10", label: "MAP@10" },
  { key: "ndcg@10", label: "NDCG@10" },
] as const;

export function BenchmarksView({ onNotify }: { onNotify?: (msg: string) => void }) {
  const [report, setReport] = useState<BenchmarkReport | null>(null);
  const [loading, setLoading] = useState(true);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [categoryFilter, setCategoryFilter] = useState<string>("all");
  const [hoveredBar, setHoveredBar] = useState<{
    metric: string;
    series: string;
    value: number;
  } | null>(null);

  useEffect(() => {
    api
      .benchmarks()
      .then(setReport)
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to load benchmarks"))
      .finally(() => setLoading(false));
  }, []);

  const handleRunLive = async () => {
    setRunning(true);
    setError(null);
    try {
      const updated = await api.runBenchmarks(25);
      setReport(updated);
      onNotify?.("Live 5-pipeline benchmark completed & published");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Live benchmark failed");
    } finally {
      setRunning(false);
    }
  };

  const exportCsv = () => {
    if (!report) return;
    const headers = ["pipeline", "recall@1", "recall@3", "recall@5", "mrr@10", "map@10", "ndcg@10", "p50_ms", "p95_ms"];
    const rows = PIPELINE_SERIES.map((s) => {
      const m = report.modes[s.key];
      return [
        s.label,
        m["recall@1"],
        m["recall@3"],
        m["recall@5"],
        m["mrr@10"],
        m["map@10"] ?? 0,
        m["ndcg@10"],
        m.p50_latency_ms,
        m.p95_latency_ms,
      ].join(",");
    });
    const blob = new Blob([[headers.join(","), ...rows].join("\n")], { type: "text/csv" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "reranklab-benchmarks.csv";
    a.click();
    URL.revokeObjectURL(url);
    onNotify?.("Downloaded benchmark CSV");
  };

  if (loading) {
    return (
      <div className="space-y-4">
        <div className="grid grid-cols-2 gap-4 lg:grid-cols-6">
          {[1, 2, 3, 4, 5, 6].map((i) => (
            <div
              key={i}
              className="h-28 animate-pulse rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
            />
          ))}
        </div>
        <div className="h-80 animate-pulse rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-surface)]" />
      </div>
    );
  }

  if (error || !report) {
    return (
      <div className="flex items-center justify-between gap-3 rounded-2xl border border-amber-500/30 bg-amber-500/10 p-6 text-sm text-amber-800 dark:text-amber-200">
        <div className="flex items-center gap-3">
          <WarningCircle size={20} />
          <div>
            <p className="font-semibold">Benchmark report not available</p>
            <p className="mt-0.5 opacity-80">
              {error || "Run `python -m rag.eval.run_benchmark` to publish results.json."}
            </p>
          </div>
        </div>
        <button
          type="button"
          onClick={() => void handleRunLive()}
          className="cursor-pointer rounded-xl bg-emerald-500 px-4 py-2 text-xs font-semibold text-zinc-950"
        >
          Run Benchmark Now
        </button>
      </div>
    );
  }

  const getModeMetric = (modeKey: keyof BenchmarkReport["modes"], metricKey: string): number => {
    const mode = report.modes[modeKey];
    if (!mode) return 0;
    if (categoryFilter === "all") {
      return Number((mode as unknown as Record<string, number>)[metricKey] ?? 0);
    }
    return Number(mode.category_breakdown?.[categoryFilter]?.[metricKey] ?? 0);
  };

  const categories = Object.keys(report.modes.hybrid_rerank.category_breakdown || {}).sort();
  const after = report.modes.hybrid_rerank;
  const before = report.modes.hybrid_rrf;
  const wtl = report.win_tie_loss_vs_hybrid;
  const missed = after.missed_at_5 || [];

  return (
    <div className="space-y-6">
      {/* Header Metadata + Actions + Category Switcher */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-5">
        <div>
          <div className="flex flex-wrap items-center gap-2.5">
            <h2 className="text-lg font-semibold text-[var(--text-primary)]">
              Before-and-After Retrieval Evaluation
            </h2>
            {wtl && (
              <span className="rounded-md border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 font-mono text-xs text-emerald-700 dark:text-emerald-400">
                {wtl.wins}W / {wtl.ties}T / {wtl.losses}L vs RRF
              </span>
            )}
          </div>
          <p className="mt-0.5 text-xs text-[var(--text-muted)]">
            {report.metadata.num_documents} documents · {report.metadata.num_chunks} chunks ·{" "}
            {report.metadata.num_queries} curated queries · Candidate Pool top_
            {report.metadata.candidate_k} (RRF k={report.metadata.rrf_k})
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <div className="flex flex-wrap items-center gap-1 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-elevated)] p-1">
            {["all", ...categories].map((cat) => (
              <button
                key={cat}
                type="button"
                onClick={() => setCategoryFilter(cat)}
                className={`cursor-pointer rounded-lg px-3 py-1.5 font-mono text-xs font-medium transition ${
                  categoryFilter === cat
                    ? "bg-emerald-500 text-zinc-950"
                    : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                {cat}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={exportCsv}
            className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-elevated)] px-3 py-2 font-mono text-xs font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
          >
            <DownloadSimple size={14} />
            CSV
          </button>

          <button
            type="button"
            disabled={running}
            onClick={() => void handleRunLive()}
            className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl bg-emerald-500 px-3.5 py-2 text-xs font-semibold text-zinc-950 transition hover:bg-emerald-400 disabled:opacity-60"
          >
            <Play size={13} weight="fill" />
            {running ? "Running..." : "Re-run Eval"}
          </button>
        </div>
      </div>

      {/* KPI Delta Row */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-6">
        {METRIC_GROUPS.map(({ key, label }) => {
          const valAfter = getModeMetric("hybrid_rerank", key);
          const valBefore = getModeMetric("hybrid_rrf", key);
          const delta = valAfter - valBefore;
          const relPct = valBefore > 0 ? (delta / valBefore) * 100 : 0;

          return (
            <div
              key={key}
              className="kpi-lift surface-glass rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-4"
            >
              <div className="flex items-center justify-between text-xs text-[var(--text-muted)]">
                <span>{label}</span>
                <TrendUp size={15} className="text-emerald-600 dark:text-emerald-400" />
              </div>
              <div className="mt-2 font-mono text-2xl font-bold text-[var(--text-primary)]">
                {valAfter.toFixed(4)}
              </div>
              <div className="mt-1.5 flex items-center justify-between font-mono text-[11px]">
                <span className="text-[var(--text-muted)]">RRF {valBefore.toFixed(4)}</span>
                <span
                  className={
                    delta >= 0
                      ? "font-semibold text-emerald-700 dark:text-emerald-400"
                      : "font-semibold text-rose-600 dark:text-rose-400"
                  }
                >
                  {delta >= 0 ? "+" : ""}
                  {delta.toFixed(4)} ({delta >= 0 ? "+" : ""}
                  {relPct.toFixed(1)}%)
                </span>
              </div>
            </div>
          );
        })}
      </div>

      {/* Interactive Grouped Bar Chart */}
      <section className="rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <ChartBar size={18} className="text-emerald-600 dark:text-emerald-400" />
            <h3 className="text-base font-semibold text-[var(--text-primary)]">
              5-Pipeline Metric Comparison ({categoryFilter})
            </h3>
          </div>

          <div className="flex flex-wrap items-center gap-4 text-xs">
            {PIPELINE_SERIES.map((s) => (
              <span
                key={s.key}
                className="inline-flex items-center gap-1.5 text-[var(--text-secondary)]"
              >
                <span className="h-2.5 w-2.5 rounded-sm" style={{ backgroundColor: s.color }} />
                {s.label}
              </span>
            ))}
          </div>
        </div>

        <div className="relative h-64 w-full">
          {hoveredBar && (
            <div className="pointer-events-none absolute right-2 top-0 z-10 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-elevated)] px-3 py-1.5 font-mono text-xs shadow-lg">
              <span className="text-[var(--text-muted)]">{hoveredBar.metric} · </span>
              <span className="font-semibold text-[var(--text-primary)]">
                {hoveredBar.series}:{" "}
              </span>
              <span className="text-emerald-600 dark:text-emerald-400">
                {hoveredBar.value.toFixed(4)}
              </span>
            </div>
          )}

          <div className="grid h-full grid-cols-6 items-end gap-3 border-b border-[var(--border-hairline)] pb-6 pt-8">
            {METRIC_GROUPS.map(({ key, label }) => (
              <div key={key} className="flex h-full flex-col items-center justify-end gap-2">
                <div className="flex h-full w-full items-end justify-center gap-1 px-0.5">
                  {PIPELINE_SERIES.map((series) => {
                    const val = getModeMetric(series.key, key);
                    const pct = Math.max(4, val * 100);
                    return (
                      <div
                        key={series.key}
                        onMouseEnter={() =>
                          setHoveredBar({ metric: label, series: series.label, value: val })
                        }
                        onMouseLeave={() => setHoveredBar(null)}
                        className="group relative flex h-full w-full max-w-[20px] flex-col items-center justify-end"
                      >
                        <span className="mb-1 hidden font-mono text-[8.5px] text-[var(--text-muted)] xl:block">
                          {val.toFixed(2)}
                        </span>
                        <div
                          style={{ height: `${pct}%`, backgroundColor: series.color }}
                          className="w-full rounded-t-md transition-all duration-200 group-hover:opacity-85"
                        />
                      </div>
                    );
                  })}
                </div>
                <span className="font-mono text-[11px] font-medium text-[var(--text-secondary)]">
                  {label}
                </span>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Full Metrics & Latency Table + Rank Transitions */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        <section className="rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-5">
          <div className="mb-3 flex items-center justify-between">
            <h3 className="text-base font-semibold text-[var(--text-primary)]">
              Ablation &amp; Latency Budget
            </h3>
            <span className="inline-flex items-center gap-1 font-mono text-xs text-[var(--text-muted)]">
              <Clock size={14} />+
              {(after.p50_latency_ms - before.p50_latency_ms).toFixed(1)} ms p50 rerank cost
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-[var(--border-hairline)] text-[var(--text-muted)]">
                  <th className="py-2.5 pr-3 font-medium">Pipeline</th>
                  <th className="py-2.5 px-2 text-right font-medium">R@1</th>
                  <th className="py-2.5 px-2 text-right font-medium">R@5</th>
                  <th className="py-2.5 px-2 text-right font-medium">MRR</th>
                  <th className="py-2.5 px-2 text-right font-medium">MAP</th>
                  <th className="py-2.5 px-2 text-right font-medium">p50</th>
                  <th className="py-2.5 pl-2 text-right font-medium">p95</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-hairline)] font-mono">
                {PIPELINE_SERIES.map((s) => {
                  const m = report.modes[s.key];
                  if (!m) return null;
                  const isWinner = s.key === "hybrid_rerank";
                  return (
                    <tr
                      key={s.key}
                      className={isWinner ? "bg-emerald-500/[0.06] text-[var(--text-primary)]" : ""}
                    >
                      <td className="py-2.5 pr-3 font-sans text-xs font-semibold">
                        <span className="inline-flex items-center gap-2">
                          <span
                            className="h-2 w-2 rounded-full"
                            style={{ backgroundColor: s.color }}
                          />
                          {s.label}
                        </span>
                      </td>
                      <td className="py-2.5 px-2 text-right">
                        {getModeMetric(s.key, "recall@1").toFixed(4)}
                      </td>
                      <td className="py-2.5 px-2 text-right">
                        {getModeMetric(s.key, "recall@5").toFixed(4)}
                      </td>
                      <td className="py-2.5 px-2 text-right">
                        {getModeMetric(s.key, "mrr@10").toFixed(4)}
                      </td>
                      <td className="py-2.5 px-2 text-right">
                        {getModeMetric(s.key, "map@10").toFixed(4)}
                      </td>
                      <td className="py-2.5 px-2 text-right text-[var(--text-muted)]">
                        {m.p50_latency_ms.toFixed(1)}ms
                      </td>
                      <td className="py-2.5 pl-2 text-right text-[var(--text-muted)]">
                        {m.p95_latency_ms.toFixed(1)}ms
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {report.weight_sweep && report.weight_sweep.length > 0 && (
            <div className="mt-5 border-t border-[var(--border-hairline)] pt-4">
              <div className="mb-2 text-xs font-semibold text-[var(--text-primary)]">
                Stage-1 Weight Sensitivity Sweep (Dense / BM25)
              </div>
              <div className="grid grid-cols-5 gap-2 font-mono text-[11px]">
                {report.weight_sweep.map((row) => (
                  <div
                    key={row.dense_weight}
                    className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-elevated)]/60 p-2 text-center"
                  >
                    <div className="text-[var(--text-muted)]">
                      {row.dense_weight}/{row.bm25_weight}
                    </div>
                    <div className="mt-0.5 font-semibold text-[var(--text-primary)]">
                      MRR {row["mrr@10"].toFixed(3)}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </section>

        <section className="rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-5">
          <div className="mb-3 flex items-center justify-between">
            <h3 className="text-base font-semibold text-[var(--text-primary)]">
              Query Rank Transitions (Before → After)
            </h3>
            <span className="font-mono text-xs text-emerald-700 dark:text-emerald-400">
              {report.rank_transitions.length} changed · {missed.length} missed@5
            </span>
          </div>

          {report.rank_transitions.length === 0 ? (
            <p className="text-sm text-[var(--text-muted)]">No rank shifts recorded.</p>
          ) : (
            <div className="space-y-2.5">
              {report.rank_transitions.map((t) => (
                <div
                  key={t.query_id}
                  className="flex items-start justify-between gap-3 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-elevated)]/60 p-3"
                >
                  <div className="min-w-0">
                    <div className="flex items-center gap-2">
                      <span className="font-mono text-xs font-semibold text-sky-700 dark:text-sky-400">
                        {t.query_id}
                      </span>
                      <span className="rounded bg-[var(--bg-surface)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--text-muted)]">
                        {t.category}
                      </span>
                    </div>
                    <p className="mt-1 text-xs leading-relaxed text-[var(--text-secondary)]">
                      {t.query}
                    </p>
                  </div>
                  <div className="shrink-0 text-right font-mono text-xs">
                    <div className="text-[var(--text-muted)]">
                      #{t.before_rank ?? ">10"} →{" "}
                      <span className="font-semibold text-[var(--text-primary)]">
                        #{t.after_rank ?? ">10"}
                      </span>
                    </div>
                    <div
                      className={`mt-0.5 inline-flex items-center gap-0.5 font-semibold ${
                        t.rank_improvement > 0
                          ? "text-emerald-700 dark:text-emerald-400"
                          : "text-rose-600 dark:text-rose-400"
                      }`}
                    >
                      <ArrowUpRight size={12} />
                      {t.rank_improvement > 0 ? `+${t.rank_improvement}` : t.rank_improvement}
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
