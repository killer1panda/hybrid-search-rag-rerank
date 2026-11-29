import { useCallback, useEffect, useState } from "react";
import {
  CaretRight,
  ChartBar,
  Code,
  Database,
  MagnifyingGlass,
  Moon,
  Stack,
  Sun,
} from "@phosphor-icons/react";
import { api } from "./api";
import { ApiView } from "./components/ApiView";
import { BenchmarksView } from "./components/BenchmarksView";
import { CorpusView } from "./components/CorpusView";
import { DocumentInspectorDrawer } from "./components/DocumentInspectorDrawer";
import { SearchWorkbench } from "./components/SearchWorkbench";
import type { FusionMethod, HealthResponse } from "./types";

type NavTab = "workbench" | "benchmarks" | "corpus" | "api";

const NAV_ITEMS: { id: NavTab; label: string; icon: typeof MagnifyingGlass }[] = [
  { id: "workbench", label: "Search Lab", icon: MagnifyingGlass },
  { id: "benchmarks", label: "Benchmarks", icon: ChartBar },
  { id: "corpus", label: "Corpus & Ingest", icon: Database },
  { id: "api", label: "API & SDK", icon: Code },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<NavTab>("workbench");
  const [darkMode, setDarkMode] = useState(true);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [inspectorOpen, setInspectorOpen] = useState(false);
  const [inspectorDocId, setInspectorDocId] = useState<string | null>(null);
  const [lastParams, setLastParams] = useState<{
    query: string;
    fusion: FusionMethod;
    topK: number;
    candidateK: number;
    denseWeight: number;
    category: string;
  }>({
    query:
      "How do I boost vector search recall on an existing Postgres index at query time without recreating it?",
    fusion: "rrf",
    topK: 5,
    candidateK: 25,
    denseWeight: 0.55,
    category: "",
  });

  const refreshHealth = useCallback(() => {
    api
      .health()
      .then(setHealth)
      .catch(() => setHealth(null));
  }, []);

  useEffect(() => {
    refreshHealth();
  }, [refreshHealth]);

  useEffect(() => {
    const root = document.documentElement;
    if (darkMode) root.classList.add("dark");
    else root.classList.remove("dark");
  }, [darkMode]);

  return (
    <div className="min-h-[100dvh] bg-[var(--bg-canvas)] text-[var(--text-primary)]">
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-50 focus:rounded-lg focus:bg-emerald-500 focus:px-3 focus:py-1.5 focus:text-xs focus:font-semibold focus:text-zinc-950"
      >
        Skip to content
      </a>

      {/* Single-line SaaS Top Bar (64px) */}
      <header className="sticky top-0 z-30 border-b border-[var(--border-hairline)] bg-[var(--bg-canvas)]/90 backdrop-blur-md">
        <div className="mx-auto flex h-16 max-w-[1400px] items-center justify-between gap-4 px-4 sm:px-6">
          <div className="flex items-center gap-6">
            <div className="flex items-center gap-2.5">
              <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-emerald-500/30 bg-emerald-500/10 text-emerald-400">
                <Stack size={18} weight="bold" />
              </div>
              <div className="leading-none">
                <span className="font-display text-base font-bold tracking-tight">
                  RerankLab
                </span>
                <span className="ml-2 hidden rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--text-muted)] sm:inline-block">
                  Hybrid RAG
                </span>
              </div>
            </div>

            <nav aria-label="Primary" className="hidden items-center gap-1 md:flex">
              {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
                const active = activeTab === id;
                return (
                  <button
                    key={id}
                    type="button"
                    onClick={() => setActiveTab(id)}
                    aria-current={active ? "page" : undefined}
                    className={`inline-flex cursor-pointer items-center gap-1.5 whitespace-nowrap rounded-lg px-3 py-1.5 text-sm font-medium transition ${
                      active
                        ? "bg-[var(--bg-elevated)] text-[var(--text-primary)] border border-[var(--border-hairline)]"
                        : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                    }`}
                  >
                    <Icon
                      size={15}
                      className={active ? "text-emerald-400" : "text-[var(--text-muted)]"}
                    />
                    {label}
                  </button>
                );
              })}
            </nav>
          </div>

          <div className="flex items-center gap-2.5">
            {health ? (
              <button
                type="button"
                onClick={() => {
                  setInspectorDocId(null);
                  setInspectorOpen(true);
                }}
                title="Browse and inspect indexed documents"
                className="inline-flex cursor-pointer items-center gap-2 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 py-1.5 font-mono text-xs transition hover:border-emerald-500/40 hover:bg-[var(--bg-elevated)] active:translate-y-[1px]"
              >
                <span className="h-2 w-2 rounded-full bg-emerald-500" />
                <span className="hidden text-[var(--text-secondary)] sm:inline">
                  {health.vector_backend}
                </span>
                <span className="hidden text-[var(--border-strong)] sm:inline">|</span>
                <span className="text-[var(--text-primary)]">
                  {health.indexed_documents} docs · {health.indexed_chunks} chunks
                </span>
                <CaretRight size={12} className="text-[var(--text-muted)]" />
              </button>
            ) : (
              <span className="hidden rounded-lg border border-[var(--border-hairline)] px-2.5 py-1 font-mono text-xs text-[var(--text-muted)] lg:inline-block">
                connecting...
              </span>
            )}

            <button
              type="button"
              onClick={() => setDarkMode((v) => !v)}
              aria-label={darkMode ? "Switch to light theme" : "Switch to dark theme"}
              className="inline-flex h-9 w-9 cursor-pointer items-center justify-center rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] transition hover:text-[var(--text-primary)]"
            >
              {darkMode ? <Sun size={16} /> : <Moon size={16} />}
            </button>
          </div>
        </div>

        {/* Mobile navigation strip */}
        <div className="flex gap-1 overflow-x-auto border-t border-[var(--border-hairline)] px-4 py-2 md:hidden">
          {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
            const active = activeTab === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => setActiveTab(id)}
                className={`inline-flex shrink-0 cursor-pointer items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium ${
                  active
                    ? "bg-emerald-500/15 text-emerald-400 border border-emerald-500/30"
                    : "text-[var(--text-secondary)]"
                }`}
              >
                <Icon size={14} />
                {label}
              </button>
            );
          })}
        </div>
      </header>

      {/* Context Header */}
      <div className="border-b border-[var(--border-hairline)] bg-workbench-grid">
        <div className="mx-auto flex max-w-[1400px] flex-wrap items-end justify-between gap-4 px-4 py-6 sm:px-6">
          <div>
            <div className="font-mono text-[11px] uppercase tracking-widest text-emerald-400">
              Two-Stage Retrieval Pipeline
            </div>
            <h1 className="mt-1 text-2xl font-bold tracking-tight text-[var(--text-primary)] sm:text-3xl">
              {activeTab === "workbench" && "Hybrid Search & Cross-Encoder Rerank Lab"}
              {activeTab === "benchmarks" && "Recall@K & MRR Evaluation Benchmarks"}
              {activeTab === "corpus" && "Corpus Inventory & Live Ingestion"}
              {activeTab === "api" && "REST API & Python SDK Reference"}
            </h1>
          </div>

          <div className="flex flex-wrap items-center gap-2 font-mono text-xs text-[var(--text-muted)]">
            <span className="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1">
              {health?.embedding_model ?? "BAAI/bge-small-en-v1.5"}
            </span>
            <span className="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1">
              {health?.cross_encoder_model ?? "cross-encoder/ms-marco-MiniLM-L-6-v2"}
            </span>
          </div>
        </div>
      </div>

      {/* Main Content */}
      <main id="main-content" className="mx-auto max-w-[1400px] px-4 py-6 sm:px-6">
        {activeTab === "workbench" && <SearchWorkbench onParamsChange={setLastParams} />}
        {activeTab === "benchmarks" && <BenchmarksView />}
        {activeTab === "corpus" && (
          <CorpusView
            onIndexUpdated={refreshHealth}
            onInspectDoc={(docId) => {
              setInspectorDocId(docId);
              setInspectorOpen(true);
            }}
          />
        )}
        {activeTab === "api" && <ApiView health={health} lastParams={lastParams} />}
      </main>

      <DocumentInspectorDrawer
        open={inspectorOpen}
        initialDocId={inspectorDocId}
        onClose={() => setInspectorOpen(false)}
        onOpenCorpusTab={() => setActiveTab("corpus")}
      />
    </div>
  );
}
