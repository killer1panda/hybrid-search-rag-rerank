import { useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowDown,
  ArrowUp,
  BookOpenText,
  CaretDown,
  CaretUp,
  Check,
  CheckCircle,
  ClockCounterClockwise,
  Command,
  Copy,
  Cube,
  DownloadSimple,
  Eye,
  Funnel,
  Lightning,
  MagnifyingGlass,
  Minus,
  ShieldWarning,
  SlidersHorizontal,
  Sparkle,
  WarningCircle,
  X,
} from "@phosphor-icons/react";
import { api } from "../api";
import type {
  CompareResponse,
  FusionMethod,
  QueryHistoryItem,
  RagAnswerResponse,
  RetrievalMode,
  ScoredChunk,
  SearchResponse,
} from "../types";
import { RichText } from "./RichText";
import { VectorSpace3D } from "./VectorSpace3D";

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

type ViewMode = "compare" | RetrievalMode;

function ChunkCard({
  chunk,
  showDelta,
  highlighted,
  highlightTerms,
  onHoverChunk,
  onCopy,
  onInspectDoc,
}: {
  chunk: ScoredChunk;
  showDelta: boolean;
  highlighted: boolean;
  highlightTerms: string[];
  onHoverChunk: (chunkId: string | null) => void;
  onCopy: (text: string, label: string) => void;
  onInspectDoc: (docId: string) => void;
}) {
  const [expanded, setExpanded] = useState(false);

  const delta = chunk.rank_delta;
  const isLong = chunk.content.length > 260;
  const preview =
    !expanded && isLong ? `${chunk.content.slice(0, 260).trimEnd()}…` : chunk.content;

  return (
    <article
      id={showDelta ? `after-chunk-${chunk.chunk_id}` : `before-chunk-${chunk.chunk_id}`}
      onMouseEnter={() => onHoverChunk(chunk.chunk_id)}
      onMouseLeave={() => onHoverChunk(null)}
      className={`rounded-xl border p-4 transition-all duration-150 ${
        highlighted
          ? "border-emerald-500 bg-emerald-500/[0.06] ring-1 ring-emerald-500/40"
          : "border-[var(--border-hairline)] bg-[var(--bg-elevated)]/60 hover:border-[var(--border-strong)]"
      }`}
    >
      <div className="flex items-start justify-between gap-3">
        <div className="flex min-w-0 items-center gap-2.5">
          <span
            className={`inline-flex h-6 w-7 shrink-0 items-center justify-center rounded-md font-mono text-xs font-semibold ${
              chunk.rank === 1 && showDelta
                ? "border border-emerald-500/30 bg-emerald-500/15 text-emerald-700 dark:text-emerald-400"
                : "border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)]"
            }`}
          >
            #{chunk.rank}
          </span>
          <button
            type="button"
            onClick={() => onInspectDoc(chunk.doc_id)}
            className="truncate text-left text-sm font-semibold text-[var(--text-primary)] hover:text-emerald-600 dark:hover:text-emerald-400 cursor-pointer"
            title="Inspect full source document"
          >
            {chunk.title}
          </button>
        </div>

        <div className="flex shrink-0 items-center gap-1.5">
          {chunk.rerank_prob !== null && chunk.rerank_prob !== undefined && (
            <span className="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0.5 font-mono text-[11px] text-[var(--text-secondary)]">
              {(chunk.rerank_prob * 100).toFixed(0)}% conf
            </span>
          )}
          {showDelta && delta !== null && delta !== undefined && (
            <span
              className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 font-mono text-xs font-medium ${
                delta > 0
                  ? "border border-emerald-500/30 bg-emerald-500/15 text-emerald-700 dark:text-emerald-400"
                  : delta < 0
                  ? "border border-rose-500/25 bg-rose-500/10 text-rose-600 dark:text-rose-400"
                  : "border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-muted)]"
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
      </div>

      <div className="mt-1.5 flex items-center justify-between gap-2 text-xs text-sky-700 dark:text-sky-400">
        <span className="truncate font-medium">{chunk.section || chunk.chunk_id}</span>
        <button
          type="button"
          onClick={() => onCopy(chunk.content, chunk.chunk_id)}
          aria-label={`Copy chunk ${chunk.chunk_id}`}
          className="inline-flex shrink-0 cursor-pointer items-center gap-1 rounded px-1.5 py-0.5 font-mono text-[10px] text-[var(--text-muted)] hover:bg-[var(--bg-surface)] hover:text-[var(--text-primary)]"
        >
          <Copy size={11} />
          Copy
        </button>
      </div>

      <p className="mt-2.5 text-[13.5px] leading-relaxed text-[var(--text-secondary)]">
        <RichText text={preview} highlightTerms={highlightTerms} />
      </p>

      {isLong && (
        <button
          type="button"
          onClick={() => setExpanded((v) => !v)}
          className="mt-1.5 inline-flex cursor-pointer items-center gap-1 text-xs font-medium text-emerald-700 hover:text-emerald-600 dark:text-emerald-400 dark:hover:text-emerald-300"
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
        <button
          type="button"
          onClick={() => onCopy(chunk.chunk_id, "chunk ID")}
          className="ml-auto cursor-pointer truncate opacity-80 hover:opacity-100"
          title="Copy chunk ID"
        >
          {chunk.chunk_id}
        </button>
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
  externalQuery,
  onConsumeExternalQuery,
  onInspectDoc,
  onNotify,
  onParamsChange,
  onCompareUpdated,
}: {
  externalQuery?: string | null;
  onConsumeExternalQuery?: () => void;
  onInspectDoc: (docId: string) => void;
  onNotify: (msg: string) => void;
  onParamsChange?: (p: {
    query: string;
    fusion: FusionMethod;
    topK: number;
    candidateK: number;
    denseWeight: number;
    category: string;
  }) => void;
  onCompareUpdated?: (cmp: CompareResponse) => void;
}) {
  const [query, setQuery] = useState(PRESET_QUERIES[0].query);
  const [viewMode, setViewMode] = useState<ViewMode>("compare");
  const [fusion, setFusion] = useState<FusionMethod>("rrf");
  const [rrfK, setRrfK] = useState(60);
  const [denseWeight, setDenseWeight] = useState(0.55);
  const [topK, setTopK] = useState(5);
  const [candidateK, setCandidateK] = useState(25);
  const [deduplicate, setDeduplicate] = useState(true);
  const [expandNeighbors, setExpandNeighbors] = useState(false);
  const [category, setCategory] = useState("");
  const [categories, setCategories] = useState<Record<string, number>>({});
  const [showTuning, setShowTuning] = useState(false);
  const [show3DInline, setShow3DInline] = useState(false);
  const [showContextPreview, setShowContextPreview] = useState(false);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [compareData, setCompareData] = useState<CompareResponse | null>(null);
  const [singleData, setSingleData] = useState<SearchResponse | null>(null);
  const [answerData, setAnswerData] = useState<RagAnswerResponse | null>(null);
  const [history, setHistory] = useState<QueryHistoryItem[]>([]);
  const [highlightedChunk, setHighlightedChunk] = useState<string | null>(null);
  const [hoveredChunkId, setHoveredChunkId] = useState<string | null>(null);

  const inputRef = useRef<HTMLInputElement>(null);

  const highlightTerms = useMemo(
    () =>
      query
        .toLowerCase()
        .split(/[^a-z0-9._-]+/)
        .filter((t) => t.length >= 3),
    [query]
  );

  useEffect(() => {
    api
      .categories()
      .then(setCategories)
      .catch(() => setCategories({}));
    api
      .history(6)
      .then(setHistory)
      .catch(() => setHistory([]));
  }, []);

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

  const runSearch = async (overrideQuery?: string, overrideMode?: ViewMode) => {
    const activeQuery = (overrideQuery ?? query).trim();
    const activeMode = overrideMode ?? viewMode;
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
      const ragMode: RetrievalMode =
        activeMode === "compare" ? "hybrid_rerank" : activeMode;

      if (activeMode === "compare") {
        const [cmp, ans] = await Promise.all([
          api.compare({
            query: activeQuery,
            fusion,
            top_k: topK,
            candidate_k: candidateK,
            dense_weight: denseWeight,
            bm25_weight: bm25Weight,
            rrf_k: rrfK,
            deduplicate,
            expand_neighbors: expandNeighbors,
            filters,
          }),
          api.answer({
            query: activeQuery,
            top_k: Math.min(topK, 4),
            mode: "hybrid_rerank",
            deduplicate,
            expand_neighbors: expandNeighbors,
            filters,
          }),
        ]);
        setCompareData(cmp);
        onCompareUpdated?.(cmp);
        setSingleData(null);
        setAnswerData(ans);
      } else {
        const [sr, ans] = await Promise.all([
          api.search({
            query: activeQuery,
            mode: activeMode,
            fusion,
            top_k: topK,
            candidate_k: candidateK,
            dense_weight: denseWeight,
            bm25_weight: bm25Weight,
            rrf_k: rrfK,
            deduplicate,
            expand_neighbors: expandNeighbors,
            filters,
          }),
          api.answer({
            query: activeQuery,
            top_k: Math.min(topK, 4),
            mode: ragMode,
            deduplicate,
            expand_neighbors: expandNeighbors,
            filters,
          }),
        ]);
        setSingleData(sr);
        setCompareData(null);
        setAnswerData(ans);
      }
      api
        .history(6)
        .then(setHistory)
        .catch(() => {});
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

  useEffect(() => {
    if (externalQuery) {
      setQuery(externalQuery);
      void runSearch(externalQuery);
      onConsumeExternalQuery?.();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [externalQuery]);

  const focusCitation = (chunkId: string) => {
    setHighlightedChunk(chunkId);
    const el =
      document.getElementById(`after-chunk-${chunkId}`) ??
      document.getElementById(`before-chunk-${chunkId}`);
    el?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  };

  const copyWithFeedback = (text: string, label: string) => {
    void navigator.clipboard.writeText(text);
    onNotify(`Copied ${label} to clipboard`);
  };

  const exportReport = () => {
    const payload = compareData ?? singleData;
    if (!payload) return;
    const blob = new Blob([JSON.stringify({ search: payload, answer: answerData }, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "reranklab-trace.json";
    a.click();
    URL.revokeObjectURL(url);
    onNotify("Exported retrieval trace JSON");
  };

  const timings = compareData?.timings ?? singleData?.timings;
  const cacheHit = compareData?.cache_hit ?? singleData?.cache_hit ?? false;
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
              className="w-full rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-elevated)] py-3 pl-10 pr-24 text-sm text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-emerald-500 focus:outline-none"
            />
            <div className="absolute right-3 top-1/2 flex -translate-y-1/2 items-center gap-1.5">
              {query && (
                <button
                  type="button"
                  aria-label="Clear query"
                  onClick={() => {
                    setQuery("");
                    inputRef.current?.focus();
                  }}
                  className="cursor-pointer rounded p-0.5 text-[var(--text-muted)] hover:bg-[var(--bg-surface)] hover:text-[var(--text-primary)]"
                >
                  <X size={14} />
                </button>
              )}
              <span className="pointer-events-none hidden items-center gap-1 rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0.5 font-mono text-[11px] text-[var(--text-muted)] sm:inline-flex">
                <Command size={11} />K
              </span>
            </div>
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
                <option value="">All categories</option>
                {Object.entries(categories).map(([cat, count]) => (
                  <option key={cat} value={cat}>
                    {cat} ({count})
                  </option>
                ))}
              </select>
            </div>

            <button
              type="button"
              onClick={() => setShowTuning((v) => !v)}
              className={`inline-flex cursor-pointer items-center gap-2 rounded-xl border px-3.5 py-3 text-sm font-medium transition active:translate-y-[1px] ${
                showTuning
                  ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-700 dark:text-emerald-400"
                  : "border-[var(--border-hairline)] bg-[var(--bg-elevated)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              }`}
            >
              <SlidersHorizontal size={16} />
              Tuning
            </button>

            <button
              type="button"
              onClick={() => setShow3DInline((v) => !v)}
              className={`inline-flex cursor-pointer items-center gap-2 rounded-xl border px-3.5 py-3 text-sm font-medium transition active:translate-y-[1px] ${
                show3DInline
                  ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-700 dark:text-emerald-400"
                  : "border-[var(--border-hairline)] bg-[var(--bg-elevated)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              }`}
            >
              <Cube size={16} />
              3D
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

        {/* Mode Switcher + Presets */}
        <div className="mt-3.5 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2">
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
                <span className="font-mono text-[10px] uppercase tracking-wider text-emerald-700 dark:text-emerald-400">
                  {p.tag}
                </span>
                <span>{p.label}</span>
              </button>
            ))}
          </div>

          <div className="flex items-center gap-1 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-elevated)] p-1 font-mono text-[11px]">
            {(
              [
                ["compare", "Diff"],
                ["bm25", "BM25"],
                ["dense", "Dense"],
                ["hybrid", "RRF"],
                ["hybrid_rerank", "Rerank"],
              ] as const
            ).map(([m, label]) => (
              <button
                key={m}
                type="button"
                onClick={() => {
                  setViewMode(m);
                  void runSearch(undefined, m);
                }}
                className={`cursor-pointer rounded-lg px-2.5 py-1 font-medium transition ${
                  viewMode === m
                    ? "bg-emerald-500 text-zinc-950"
                    : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        {/* Inline Retrieval Tuning Drawer */}
        {showTuning && (
          <div className="mt-4 grid grid-cols-1 gap-4 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-elevated)]/70 p-4 md:grid-cols-3 lg:grid-cols-6">
            <div>
              <span className="block text-xs font-medium text-[var(--text-secondary)]">
                Fusion Strategy
              </span>
              <div className="mt-1.5 grid grid-cols-2 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-0.5">
                {(["rrf", "weighted"] as const).map((m) => (
                  <button
                    key={m}
                    type="button"
                    onClick={() => setFusion(m)}
                    className={`cursor-pointer rounded-md py-1.5 font-mono text-xs font-medium transition ${
                      fusion === m
                        ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-400"
                        : "text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                    }`}
                  >
                    {m === "rrf" ? "RRF" : "Weighted"}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <label
                htmlFor="dense-weight-slider"
                className="flex justify-between text-xs font-medium text-[var(--text-secondary)]"
              >
                <span>Dense / BM25</span>
                <span className="font-mono text-[var(--text-primary)]">
                  {denseWeight.toFixed(2)} / {(1 - denseWeight).toFixed(2)}
                </span>
              </label>
              <input
                id="dense-weight-slider"
                name="dense_weight"
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={denseWeight}
                onChange={(e) => setDenseWeight(Number(e.target.value))}
                className="mt-2.5 w-full cursor-pointer accent-emerald-500"
              />
            </div>

            <div>
              <label
                htmlFor="rrf-k-slider"
                className="flex justify-between text-xs font-medium text-[var(--text-secondary)]"
              >
                <span>RRF k</span>
                <span className="font-mono text-[var(--text-primary)]">{rrfK}</span>
              </label>
              <input
                id="rrf-k-slider"
                name="rrf_k"
                type="range"
                min={10}
                max={120}
                step={10}
                value={rrfK}
                onChange={(e) => setRrfK(Number(e.target.value))}
                className="mt-2.5 w-full cursor-pointer accent-emerald-500"
              />
            </div>

            <div>
              <label
                htmlFor="candidate-k-select"
                className="block text-xs font-medium text-[var(--text-secondary)]"
              >
                Candidate Pool (K)
              </label>
              <select
                id="candidate-k-select"
                name="candidate_k"
                value={candidateK}
                onChange={(e) => setCandidateK(Number(e.target.value))}
                className="mt-1.5 w-full cursor-pointer rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 py-1.5 font-mono text-xs text-[var(--text-primary)]"
              >
                {[10, 20, 25, 40].map((v) => (
                  <option key={v} value={v}>
                    Top {v}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label
                htmlFor="top-k-select"
                className="block text-xs font-medium text-[var(--text-secondary)]"
              >
                Final Results
              </label>
              <select
                id="top-k-select"
                name="top_k"
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
                className="mt-1.5 w-full cursor-pointer rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 py-1.5 font-mono text-xs text-[var(--text-primary)]"
              >
                {[3, 5, 8, 10].map((v) => (
                  <option key={v} value={v}>
                    Top {v}
                  </option>
                ))}
              </select>
            </div>

            <div className="flex flex-col justify-center gap-2 text-xs">
              <label className="inline-flex cursor-pointer items-center gap-2 text-[var(--text-secondary)]">
                <input
                  id="dedup-toggle"
                  name="deduplicate"
                  type="checkbox"
                  checked={deduplicate}
                  onChange={(e) => setDeduplicate(e.target.checked)}
                  className="accent-emerald-500"
                />
                Deduplicate overlap
              </label>
              <label className="inline-flex cursor-pointer items-center gap-2 text-[var(--text-secondary)]">
                <input
                  id="neighbor-toggle"
                  name="expand_neighbors"
                  type="checkbox"
                  checked={expandNeighbors}
                  onChange={(e) => setExpandNeighbors(e.target.checked)}
                  className="accent-emerald-500"
                />
                Expand neighbors
              </label>
            </div>
          </div>
        )}

        {/* Recent Query History Chips */}
        {history.length > 0 && (
          <div className="mt-3 flex flex-wrap items-center gap-2 text-xs">
            <span className="inline-flex items-center gap-1 text-[var(--text-muted)]">
              <ClockCounterClockwise size={13} />
              Recent:
            </span>
            {history.slice(0, 4).map((h, i) => (
              <button
                key={`${h.timestamp_utc}-${i}`}
                type="button"
                onClick={() => {
                  setQuery(h.query);
                  void runSearch(h.query);
                }}
                className="max-w-[240px] cursor-pointer truncate rounded-md border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-2 py-0.5 text-[11px] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              >
                {h.query}
              </button>
            ))}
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
                <span className="inline-flex items-center gap-1.5 text-emerald-700 dark:text-emerald-400">
                  <span className="h-2 w-2 rounded-full bg-emerald-500" />
                  Cross-Encoder {timings.rerank_ms.toFixed(1)}ms
                </span>
                {cacheHit && (
                  <span className="rounded border border-emerald-500/30 bg-emerald-500/15 px-1.5 py-0.5 text-[10px] text-emerald-700 dark:text-emerald-400">
                    CACHE HIT
                  </span>
                )}
              </div>

              <div className="flex items-center gap-3">
                <span className="font-mono text-xs font-semibold text-[var(--text-primary)]">
                  Total {timings.total_ms.toFixed(1)} ms
                </span>
                <button
                  type="button"
                  onClick={exportReport}
                  className="inline-flex cursor-pointer items-center gap-1 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-elevated)] px-2 py-0.5 font-mono text-[11px] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                >
                  <DownloadSimple size={12} />
                  Trace JSON
                </button>
              </div>
            </div>
            <div className="mt-2 flex h-1.5 w-full overflow-hidden rounded-full bg-[var(--bg-elevated)]">
              <div style={{ width: `${(timings.bm25_ms / totalMs) * 100}%` }} className="bg-zinc-400" />
              <div style={{ width: `${(timings.dense_ms / totalMs) * 100}%` }} className="bg-sky-400" />
              <div style={{ width: `${(timings.fusion_ms / totalMs) * 100}%` }} className="bg-amber-400" />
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
          className="flex items-center gap-2.5 rounded-xl border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-sm text-rose-700 dark:text-rose-300"
        >
          <WarningCircle size={18} className="shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {show3DInline && (
        <VectorSpace3D
          query={compareData?.query ?? singleData?.query ?? query}
          beforeChunks={compareData?.before_rerank ?? []}
          afterChunks={compareData?.after_rerank ?? singleData?.results ?? []}
          heightClass="h-[400px]"
          onInspectDoc={onInspectDoc}
        />
      )}

      {/* Grounded RAG Answer */}
      {answerData && !loading && (
        <section
          className={`rounded-2xl border p-5 ${
            answerData.abstained
              ? "border-amber-500/40 bg-amber-500/[0.06]"
              : "border-emerald-500/30 bg-emerald-500/[0.04]"
          }`}
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div
              className={`inline-flex items-center gap-2 text-xs font-semibold uppercase tracking-wider ${
                answerData.abstained
                  ? "text-amber-700 dark:text-amber-400"
                  : "text-emerald-700 dark:text-emerald-400"
              }`}
            >
              {answerData.abstained ? (
                <>
                  <ShieldWarning size={15} weight="fill" />
                  Confidence Abstention Gate Triggered
                </>
              ) : (
                <>
                  <Sparkle size={15} weight="fill" />
                  Grounded Synthesis
                </>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-2">
              {answerData.verified_citations.length > 0 && (
                <span className="inline-flex items-center gap-1 rounded-md border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 font-mono text-[11px] text-emerald-700 dark:text-emerald-400">
                  <Check size={11} weight="bold" />
                  {answerData.verified_citations.length} verified citations
                </span>
              )}
              <span className="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-0.5 font-mono text-[11px] text-[var(--text-muted)]">
                {answerData.generator_backend} · {answerData.timings.generation_ms.toFixed(1)} ms
              </span>
              {answerData.context_preview.length > 0 && (
                <button
                  type="button"
                  onClick={() => setShowContextPreview((v) => !v)}
                  className="inline-flex cursor-pointer items-center gap-1 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-0.5 font-mono text-[11px] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                >
                  <Eye size={12} />
                  {showContextPreview ? "Hide XML Context" : "XML Context"}
                </button>
              )}
            </div>
          </div>

          <p className="mt-2.5 max-w-[85ch] text-sm leading-relaxed text-[var(--text-primary)]">
            <RichText text={answerData.answer} highlightTerms={highlightTerms} />
          </p>

          {showContextPreview && answerData.context_preview.length > 0 && (
            <pre className="mt-3 max-h-60 overflow-auto rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-canvas)] p-3 font-mono text-[11px] leading-relaxed text-[var(--text-secondary)]">
              <code>{answerData.context_preview.join("\n")}</code>
            </pre>
          )}

          {answerData.citations.length > 0 && (
            <div className="mt-3.5 flex flex-wrap gap-2">
              {answerData.citations.map((c) => (
                <button
                  key={c.chunk_id}
                  type="button"
                  onClick={() => focusCitation(c.chunk_id)}
                  className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1 text-xs text-[var(--text-secondary)] transition hover:border-emerald-500/50 hover:text-[var(--text-primary)]"
                >
                  <BookOpenText size={13} className="text-emerald-600 dark:text-emerald-400" />
                  <span className="font-mono font-semibold text-emerald-700 dark:text-emerald-400">
                    [{c.citation_index}]
                  </span>
                  <span className="max-w-[220px] truncate">{c.section || c.title}</span>
                </button>
              ))}
            </div>
          )}
        </section>
      )}

      {/* Results: Compare Diff OR Single Mode */}
      {viewMode === "compare" ? (
        <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <div className="rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-5">
            <div className="mb-4 flex items-center justify-between border-b border-[var(--border-hairline)] pb-3">
              <div>
                <h2 className="text-base font-semibold text-[var(--text-primary)]">
                  Stage 1 · Before Rerank
                </h2>
                <p className="text-xs text-[var(--text-muted)]">
                  BM25 + Dense Bi-Encoder merged via {fusion.toUpperCase()} (k={rrfK})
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
                <p>No chunks matched your query and metadata filter.</p>
                {category && (
                  <button
                    type="button"
                    onClick={() => setCategory("")}
                    className="mt-2 cursor-pointer text-xs font-medium text-emerald-600 dark:text-emerald-400 hover:underline"
                  >
                    Clear category filter
                  </button>
                )}
              </div>
            ) : (
              <div className="space-y-3">
                {compareData.before_rerank.map((chunk) => (
                  <ChunkCard
                    key={`before-${chunk.chunk_id}`}
                    chunk={chunk}
                    showDelta={false}
                    highlighted={hoveredChunkId === chunk.chunk_id}
                    highlightTerms={highlightTerms}
                    onHoverChunk={setHoveredChunkId}
                    onCopy={copyWithFeedback}
                    onInspectDoc={onInspectDoc}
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
                    <span className="inline-flex items-center gap-1 rounded-md bg-emerald-500/15 px-2 py-0.5 font-mono text-[11px] font-semibold text-emerald-700 dark:text-emerald-400">
                      <CheckCircle size={12} weight="fill" />
                      {compareData.promoted_chunks.length} promoted
                    </span>
                  )}
                </h2>
                <p className="text-xs text-[var(--text-muted)]">
                  Full query-chunk self-attention via ms-marco-MiniLM-L-6-v2
                </p>
              </div>
              <span className="rounded-md border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 font-mono text-xs text-emerald-700 dark:text-emerald-400">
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
                    highlighted={
                      highlightedChunk === chunk.chunk_id || hoveredChunkId === chunk.chunk_id
                    }
                    highlightTerms={highlightTerms}
                    onHoverChunk={setHoveredChunkId}
                    onCopy={copyWithFeedback}
                    onInspectDoc={onInspectDoc}
                  />
                ))}
              </div>
            )}
          </div>
        </section>
      ) : (
        <section className="rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-5">
          <div className="mb-4 flex items-center justify-between border-b border-[var(--border-hairline)] pb-3">
            <div>
              <h2 className="text-base font-semibold text-[var(--text-primary)]">
                Single Mode · {viewMode}
              </h2>
              <p className="text-xs text-[var(--text-muted)]">
                Evaluated {singleData?.total_candidates_considered ?? 0} candidates
              </p>
            </div>
          </div>

          {loading ? (
            <ColumnSkeleton />
          ) : !singleData || singleData.results.length === 0 ? (
            <div className="rounded-xl border border-dashed border-[var(--border-hairline)] p-8 text-center text-sm text-[var(--text-muted)]">
              No chunks matched this query in `{viewMode}` mode.
            </div>
          ) : (
            <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
              {singleData.results.map((chunk) => (
                <ChunkCard
                  key={`single-${chunk.chunk_id}`}
                  chunk={chunk}
                  showDelta={viewMode === "hybrid_rerank"}
                  highlighted={highlightedChunk === chunk.chunk_id}
                  highlightTerms={highlightTerms}
                  onHoverChunk={setHoveredChunkId}
                  onCopy={copyWithFeedback}
                  onInspectDoc={onInspectDoc}
                />
              ))}
            </div>
          )}
        </section>
      )}
    </div>
  );
}
