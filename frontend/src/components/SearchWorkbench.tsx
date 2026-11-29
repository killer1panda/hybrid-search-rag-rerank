import { useEffect, useRef, useState } from "react";
import {
  ArrowDown,
  ArrowUp,
  BookOpenText,
  CaretDown,
  CaretUp,
  CheckCircle,
  Command,
  Funnel,
  Lightning,
  MagnifyingGlass,
  Minus,
  SlidersHorizontal,
  Sparkle,
  WarningCircle,
} from "@phosphor-icons/react";
import { api } from "../api";
import type {
  CompareResponse,
  FusionMethod,
  RagAnswerResponse,
  ScoredChunk,
} from "../types";

const PRESET_QUERIES = [
  {
    label: "HNSW query-time recall",
    tag: "precision",
    query:
      "How do I boost vector search recall on an existing Postgres index at query time without recreating it?",
  },
  {
    label: "ERR_PGVEC_409",
    tag: "lexical",
    query: "ERR_PGVEC_409 dimension mismatch",
  },
  {
    label: "Incompatible scales fusion",
    tag: "semantic",
    query:
      "How do you merge lexical and vector rankings when their raw similarity scores live on incompatible scales?",
  },
  {
    label: "Reranker load shedding",
    tag: "semantic",
    query:
      "What should our search API do during traffic spikes if cross-encoder CPU queues exceed 250 ms?",
  },
  {
    label: "Redis volatile-lru vs allkeys-lru",
    tag: "precision",
    query:
      "Which Redis eviction policy keeps durable session keys safe while dropping TTL cache entries?",
  },
];

const CATEGORIES = [
  "",
  "databases",
  "retrieval",
  "backend",
  "infrastructure",
  "architecture",
  "security",
  "evaluation",
  "observability",
  "incidents",
];

function RichText({ text }: { text: string }) {
  const parts = text.split(/(`[^`]+`)/g);
  return (
    <>
      {parts.map((part, i) =>
        part.startsWith("`") && part.endsWith("`") && part.length > 2 ? (
          <code
            key={i}
            className="mx-0.5 rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0.5 font-mono text-[12px] text-emerald-400"
          >
            {part.slice(1, -1)}
          </code>
        ) : (
          <span key={i}>{part}</span>
        )
      )}
    </>
  );
}

function ChunkCard({
  chunk,
  showDelta,
  highlighted,
}: {
  chunk: ScoredChunk;
  showDelta: boolean;
  highlighted: boolean;
}) {
  const [expanded, setExpanded] = useState(false);

  const delta = chunk.rank_delta;
  const isLong = chunk.content.length > 260;
  const preview =
    !expanded && isLong ? `${chunk.content.slice(0, 260).trimEnd()}…` : chunk.content;

  return (
    <article
      id={showDelta ? `after-chunk-${chunk.chunk_id}` : undefined}
      className={`rounded-xl border p-4 transition-all duration-200 ${
        highlighted
          ? "border-emerald-500 bg-emerald-500/5 ring-1 ring-emerald-500/40"
          : "border-[var(--border-hairline)] bg-[var(--bg-elevated)]/60 hover:border-[var(--border-strong)]"
      }`}
    >
      <div className="flex items-start justify-between gap-3">
        <div className="flex items-center gap-2.5 min-w-0">
          <span
            className={`inline-flex h-6 w-7 shrink-0 items-center justify-center rounded-md font-mono text-xs font-semibold ${
              chunk.rank === 1 && showDelta
                ? "bg-emerald-500/15 text-emerald-400 border border-emerald-500/30"
                : "bg-[var(--bg-surface)] text-[var(--text-secondary)] border border-[var(--border-hairline)]"
            }`}
          >
            #{chunk.rank}
          </span>
          <h3 className="truncate text-sm font-semibold text-[var(--text-primary)]">
            {chunk.title}
          </h3>
        </div>

        {showDelta && delta !== null && delta !== undefined && (
          <span
            className={`inline-flex shrink-0 items-center gap-1 rounded-md px-2 py-0.5 font-mono text-xs font-medium ${
              delta > 0
                ? "bg-emerald-500/15 text-emerald-400 border border-emerald-500/30"
                : delta < 0
                ? "bg-rose-500/10 text-rose-400 border border-rose-500/25"
                : "bg-[var(--bg-surface)] text-[var(--text-muted)] border border-[var(--border-hairline)]"
            }`}
          >
            {delta > 0 ? (
              <>
                <ArrowUp size={12} weight="bold" />+{delta} from #{chunk.fusion_rank}
              </>
            ) : delta < 0 ? (
              <>
                <ArrowDown size={12} weight="bold" />
                {delta} from #{chunk.fusion_rank}
              </>
            ) : (
              <>
                <Minus size={12} weight="bold" />
                held #{chunk.fusion_rank}
              </>
            )}
          </span>
        )}
      </div>

      <div className="mt-1.5 flex items-center gap-2 text-xs text-sky-400">
        <span className="truncate font-medium">{chunk.section || chunk.chunk_id}</span>
      </div>

      <p className="mt-2.5 text-[13.5px] leading-relaxed text-[var(--text-secondary)]">
        <RichText text={preview} />
      </p>

      {isLong && (
        <button
          type="button"
          onClick={() => setExpanded((v) => !v)}
          className="mt-1.5 inline-flex cursor-pointer items-center gap-1 text-xs font-medium text-emerald-400 hover:text-emerald-300"
        >
          {expanded ? (
            <>
              Show less <CaretUp size={12} />
            </>
          ) : (
            <>
              Read full chunk <CaretDown size={12} />
            </>
          )}
        </button>
      )}

      <div className="mt-3 flex flex-wrap items-center gap-2 border-t border-[var(--border-hairline)] pt-2.5 font-mono text-[11px] text-[var(--text-muted)]">
        <span className="rounded bg-[var(--bg-surface)] px-1.5 py-0.5 text-[var(--text-primary)]">
          score {chunk.score.toFixed(4)}
        </span>
        <span>bm25 {chunk.bm25_rank ? `#${chunk.bm25_rank}` : "—"}</span>
        <span>dense {chunk.dense_rank ? `#${chunk.dense_rank}` : "—"}</span>
        <span className="ml-auto truncate opacity-75">{chunk.chunk_id}</span>
      </div>
    </article>
  );
}

function ColumnSkeleton() {
  return (
    <div className="space-y-3" aria-busy="true" aria-label="Loading search results">
      {[1, 2, 3].map((i) => (
        <div
          key={i}
          className="animate-pulse rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-elevated)]/40 p-4"
        >
          <div className="flex items-center gap-2">
            <div className="h-6 w-7 rounded bg-[var(--border-hairline)]" />
            <div className="h-4 w-48 rounded bg-[var(--border-hairline)]" />
          </div>
          <div className="mt-2 h-3 w-36 rounded bg-[var(--border-hairline)]" />
          <div className="mt-3 space-y-1.5">
            <div className="h-3 w-full rounded bg-[var(--border-hairline)]" />
            <div className="h-3 w-5/6 rounded bg-[var(--border-hairline)]" />
          </div>
        </div>
      ))}
    </div>
  );
}

export function SearchWorkbench({
  onParamsChange,
}: {
  onParamsChange?: (p: {
    query: string;
    fusion: FusionMethod;
    topK: number;
    candidateK: number;
    denseWeight: number;
    category: string;
  }) => void;
}) {
  const [query, setQuery] = useState(PRESET_QUERIES[0].query);
  const [fusion, setFusion] = useState<FusionMethod>("rrf");
  const [denseWeight, setDenseWeight] = useState(0.55);
  const [topK, setTopK] = useState(5);
  const [candidateK, setCandidateK] = useState(25);
  const [category, setCategory] = useState("");
  const [showTuning, setShowTuning] = useState(false);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [compareData, setCompareData] = useState<CompareResponse | null>(null);
  const [answerData, setAnswerData] = useState<RagAnswerResponse | null>(null);
  const [highlightedChunk, setHighlightedChunk] = useState<string | null>(null);

  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    const handler = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        inputRef.current?.focus();
      }
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, []);

  const runSearch = async (overrideQuery?: string) => {
    const activeQuery = (overrideQuery ?? query).trim();
    if (!activeQuery) {
      setError("Enter a search query or choose one of the diagnostic presets below.");
      return;
    }

    setLoading(true);
    setError(null);
    setHighlightedChunk(null);
    const filters = category ? { category } : null;
    const bm25Weight = Number((1 - denseWeight).toFixed(2));

    onParamsChange?.({
      query: activeQuery,
      fusion,
      topK,
      candidateK,
      denseWeight,
      category,
    });

    try {
      const [cmp, ans] = await Promise.all([
        api.compare({
          query: activeQuery,
          fusion,
          top_k: topK,
          candidate_k: candidateK,
          dense_weight: denseWeight,
          bm25_weight: bm25Weight,
          rrf_k: 60,
          filters,
        }),
        api.answer({
          query: activeQuery,
          top_k: Math.min(topK, 4),
          filters,
        }),
      ]);
      setCompareData(cmp);
      setAnswerData(ans);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to execute retrieval request.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void runSearch(PRESET_QUERIES[0].query);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const focusCitation = (chunkId: string) => {
    setHighlightedChunk(chunkId);
    const el = document.getElementById(`after-chunk-${chunkId}`);
    el?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  };

  const timings = compareData?.timings;
  const totalMs = Math.max(timings?.total_ms || 1, 1);

  return (
    <div className="space-y-6">
      {/* Query Console */}
      <section className="rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-5 shadow-sm">
        <div className="flex flex-col gap-3 lg:flex-row lg:items-center">
          <div className="relative flex-1">
            <MagnifyingGlass
              size={18}
              className="pointer-events-none absolute left-3.5 top-1/2 -translate-y-1/2 text-[var(--text-muted)]"
            />
            <input
              ref={inputRef}
              id="query-input"
              name="query"
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") void runSearch();
              }}
              aria-label="Search knowledge base"
              placeholder="Ask an architecture question or query exact error codes (e.g. ERR_PGVEC_409)..."
              className="w-full rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-elevated)] py-3 pl-10 pr-20 text-sm text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-emerald-500 focus:outline-none"
            />
            <span className="pointer-events-none absolute right-3 top-1/2 hidden -translate-y-1/2 items-center gap-1 rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0.5 font-mono text-[11px] text-[var(--text-muted)] sm:inline-flex">
              <Command size={11} />K
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <div className="relative">
              <Funnel
                size={15}
                className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-[var(--text-muted)]"
              />
              <select
                id="category-filter"
                name="category"
                aria-label="Filter by category"
                value={category}
                onChange={(e) => setCategory(e.target.value)}
                className="cursor-pointer rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-elevated)] py-3 pl-8 pr-8 text-sm text-[var(--text-primary)] focus:border-emerald-500 focus:outline-none"
              >
                {CATEGORIES.map((cat) => (
                  <option key={cat || "all"} value={cat}>
                    {cat ? `category: ${cat}` : "All categories"}
                  </option>
                ))}
              </select>
            </div>

            <button
              type="button"
              onClick={() => setShowTuning((v) => !v)}
              className={`inline-flex cursor-pointer items-center gap-2 rounded-xl border px-3.5 py-3 text-sm font-medium transition active:translate-y-[1px] ${
                showTuning
                  ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-400"
                  : "border-[var(--border-hairline)] bg-[var(--bg-elevated)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              }`}
            >
              <SlidersHorizontal size={16} />
              Tuning
            </button>

            <button
              type="button"
              disabled={loading}
              onClick={() => void runSearch()}
              className="inline-flex cursor-pointer items-center gap-2 whitespace-nowrap rounded-xl bg-emerald-500 px-5 py-3 text-sm font-semibold text-zinc-950 transition hover:bg-emerald-400 active:translate-y-[1px] disabled:cursor-wait disabled:opacity-60"
            >
              <Lightning size={16} weight="fill" />
              {loading ? "Running..." : "Compare & Answer"}
            </button>
          </div>
        </div>

        {/* Presets */}
        <div className="mt-3.5 flex flex-wrap items-center gap-2">
          <span className="text-xs font-medium text-[var(--text-muted)]">Presets:</span>
          {PRESET_QUERIES.map((p) => (
            <button
              key={p.label}
              type="button"
              onClick={() => {
                setQuery(p.query);
                void runSearch(p.query);
              }}
              className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-elevated)] px-2.5 py-1 text-xs text-[var(--text-secondary)] transition hover:border-emerald-500/40 hover:text-[var(--text-primary)]"
            >
              <span className="font-mono text-[10px] uppercase tracking-wider text-emerald-400">
                {p.tag}
              </span>
              <span>{p.label}</span>
            </button>
          ))}
        </div>

        {/* Inline Retrieval Tuning Drawer */}
        {showTuning && (
          <div className="mt-4 grid grid-cols-1 gap-4 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-elevated)]/70 p-4 md:grid-cols-4">
            <div>
              <label className="block text-xs font-medium text-[var(--text-secondary)]">
                Fusion Strategy
              </label>
              <div className="mt-1.5 grid grid-cols-2 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-0.5">
                {(["rrf", "weighted"] as const).map((m) => (
                  <button
                    key={m}
                    type="button"
                    onClick={() => setFusion(m)}
                    className={`cursor-pointer rounded-md py-1.5 font-mono text-xs font-medium transition ${
                      fusion === m
                        ? "bg-emerald-500/15 text-emerald-400"
                        : "text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                    }`}
                  >
                    {m === "rrf" ? "RRF (k=60)" : "Weighted"}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <div className="flex justify-between text-xs font-medium text-[var(--text-secondary)]">
                <span>Dense / BM25 Mix</span>
                <span className="font-mono text-[var(--text-primary)]">
                  {denseWeight.toFixed(2)} / {(1 - denseWeight).toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={denseWeight}
                onChange={(e) => setDenseWeight(Number(e.target.value))}
                className="mt-2.5 w-full accent-emerald-500 cursor-pointer"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-[var(--text-secondary)]">
                Stage-1 Candidate Pool (K)
              </label>
              <select
                value={candidateK}
                onChange={(e) => setCandidateK(Number(e.target.value))}
                className="mt-1.5 w-full cursor-pointer rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 py-1.5 font-mono text-xs text-[var(--text-primary)]"
              >
                {[10, 20, 25, 40].map((v) => (
                  <option key={v} value={v}>
                    Top {v} candidates
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-xs font-medium text-[var(--text-secondary)]">
                Final Returned Chunks
              </label>
              <select
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
                className="mt-1.5 w-full cursor-pointer rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 py-1.5 font-mono text-xs text-[var(--text-primary)]"
              >
                {[3, 5, 8, 10].map((v) => (
                  <option key={v} value={v}>
                    Top {v} results
                  </option>
                ))}
              </select>
            </div>
          </div>
        )}

        {/* Pipeline Latency Waterfall */}
        {timings && (
          <div className="mt-4 border-t border-[var(--border-hairline)] pt-3.5">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <div className="flex flex-wrap items-center gap-3 font-mono text-[var(--text-secondary)]">
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2 w-2 rounded-full bg-zinc-400" />
                  BM25 {timings.bm25_ms.toFixed(1)}ms
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2 w-2 rounded-full bg-sky-400" />
                  Dense {timings.dense_ms.toFixed(1)}ms
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2 w-2 rounded-full bg-amber-400" />
                  Fusion {timings.fusion_ms.toFixed(1)}ms
                </span>
                <span className="inline-flex items-center gap-1.5 text-emerald-400">
                  <span className="h-2 w-2 rounded-full bg-emerald-400" />
                  Cross-Encoder {timings.rerank_ms.toFixed(1)}ms
                </span>
              </div>
              <span className="font-mono text-xs font-semibold text-[var(--text-primary)]">
                Total {timings.total_ms.toFixed(1)} ms
              </span>
            </div>
            <div className="mt-2 flex h-1.5 w-full overflow-hidden rounded-full bg-[var(--bg-elevated)]">
              <div
                style={{ width: `${(timings.bm25_ms / totalMs) * 100}%` }}
                className="bg-zinc-400"
              />
              <div
                style={{ width: `${(timings.dense_ms / totalMs) * 100}%` }}
                className="bg-sky-400"
              />
              <div
                style={{ width: `${(timings.fusion_ms / totalMs) * 100}%` }}
                className="bg-amber-400"
              />
              <div
                style={{ width: `${(timings.rerank_ms / totalMs) * 100}%` }}
                className="bg-emerald-500"
              />
            </div>
          </div>
        )}
      </section>

      {error && (
        <div
          role="alert"
          className="flex items-center gap-2.5 rounded-xl border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-sm text-rose-300"
        >
          <WarningCircle size={18} className="shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* Grounded RAG Answer */}
      {answerData && !loading && (
        <section className="rounded-2xl border border-emerald-500/30 bg-emerald-500/[0.04] p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="inline-flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-emerald-400">
              <Sparkle size={15} weight="fill" />
              Grounded Synthesis
            </div>
            <span className="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-0.5 font-mono text-[11px] text-[var(--text-muted)]">
              {answerData.generator_backend} · {answerData.timings.generation_ms.toFixed(1)} ms
            </span>
          </div>
          <p className="mt-2.5 max-w-[85ch] text-sm leading-relaxed text-[var(--text-primary)]">
            <RichText text={answerData.answer} />
          </p>
          {answerData.citations.length > 0 && (
            <div className="mt-3.5 flex flex-wrap gap-2">
              {answerData.citations.map((c) => (
                <button
                  key={c.chunk_id}
                  type="button"
                  onClick={() => focusCitation(c.chunk_id)}
                  className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1 text-xs text-[var(--text-secondary)] transition hover:border-emerald-500/50 hover:text-[var(--text-primary)]"
                >
                  <BookOpenText size={13} className="text-emerald-400" />
                  <span className="font-mono font-semibold text-emerald-400">
                    [{c.citation_index}]
                  </span>
                  <span className="truncate max-w-[220px]">{c.section || c.title}</span>
                </button>
              ))}
            </div>
          )}
        </section>
      )}

      {/* Side-by-Side Before vs After Rerank Diff */}
      <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-5">
          <div className="mb-4 flex items-center justify-between border-b border-[var(--border-hairline)] pb-3">
            <div>
              <h2 className="text-base font-semibold text-[var(--text-primary)]">
                Stage 1 · Before Rerank
              </h2>
              <p className="text-xs text-[var(--text-muted)]">
                BM25 + Dense Bi-Encoder merged via {fusion.toUpperCase()}
              </p>
            </div>
            <span className="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-elevated)] px-2.5 py-1 font-mono text-xs text-[var(--text-secondary)]">
              First-Stage Fusion
            </span>
          </div>

          {loading ? (
            <ColumnSkeleton />
          ) : !compareData || compareData.before_rerank.length === 0 ? (
            <div className="rounded-xl border border-dashed border-[var(--border-hairline)] p-8 text-center text-sm text-[var(--text-muted)]">
              No chunks matched your query and metadata filter. Try clearing the category filter.
            </div>
          ) : (
            <div className="space-y-3">
              {compareData.before_rerank.map((chunk) => (
                <ChunkCard
                  key={`before-${chunk.chunk_id}`}
                  chunk={chunk}
                  showDelta={false}
                  highlighted={false}
                />
              ))}
            </div>
          )}
        </div>

        <div className="rounded-2xl border border-emerald-500/25 bg-[var(--bg-surface)] p-5">
          <div className="mb-4 flex items-center justify-between border-b border-[var(--border-hairline)] pb-3">
            <div>
              <h2 className="flex items-center gap-2 text-base font-semibold text-[var(--text-primary)]">
                Stage 2 · After Cross-Encoder
                {compareData && compareData.promoted_chunks.length > 0 && (
                  <span className="inline-flex items-center gap-1 rounded-md bg-emerald-500/15 px-2 py-0.5 font-mono text-[11px] font-semibold text-emerald-400">
                    <CheckCircle size={12} weight="fill" />
                    {compareData.promoted_chunks.length} promoted
                  </span>
                )}
              </h2>
              <p className="text-xs text-[var(--text-muted)]">
                Full query-chunk self-attention via ms-marco-MiniLM-L-6-v2
              </p>
            </div>
            <span className="rounded-md border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 font-mono text-xs text-emerald-400">
              Precision Gate
            </span>
          </div>

          {loading ? (
            <ColumnSkeleton />
          ) : !compareData || compareData.after_rerank.length === 0 ? (
            <div className="rounded-xl border border-dashed border-[var(--border-hairline)] p-8 text-center text-sm text-[var(--text-muted)]">
              No chunks available for Cross-Encoder scoring.
            </div>
          ) : (
            <div className="space-y-3">
              {compareData.after_rerank.map((chunk) => (
                <ChunkCard
                  key={`after-${chunk.chunk_id}`}
                  chunk={chunk}
                  showDelta={true}
                  highlighted={highlightedChunk === chunk.chunk_id}
                />
              ))}
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
