import { useCallback, useEffect, useState } from "react";
import {
  CaretRight,
  ChartBar,
  CheckCircle,
  Code,
  Cube,
  Database,
  Keyboard,
  MagnifyingGlass,
  Moon,
  Stack,
  Sun,
  X,
} from "@phosphor-icons/react";
import { api } from "./api";
import { ApiView } from "./components/ApiView";
import { BenchmarksView } from "./components/BenchmarksView";
import { CorpusView } from "./components/CorpusView";
import { DocumentInspectorDrawer } from "./components/DocumentInspectorDrawer";
import { SearchWorkbench } from "./components/SearchWorkbench";
import { VectorSpace3D } from "./components/VectorSpace3D";
import type { CompareResponse, FusionMethod, HealthResponse } from "./types";

type NavTab = "workbench" | "manifold" | "benchmarks" | "corpus" | "api";

const NAV_ITEMS: { id: NavTab; label: string; icon: typeof MagnifyingGlass }[] = [
  { id: "workbench", label: "Search Lab", icon: MagnifyingGlass },
  { id: "manifold", label: "3D Manifold", icon: Cube },
  { id: "benchmarks", label: "Benchmarks", icon: ChartBar },
  { id: "corpus", label: "Corpus & Ingest", icon: Database },
  { id: "api", label: "API & SDK", icon: Code },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<NavTab>("workbench");
  const [darkMode, setDarkMode] = useState<boolean>(() => {
    const saved = localStorage.getItem("reranklab_theme");
    if (saved === "light") return false;
    if (saved === "dark") return true;
    return window.matchMedia?.("(prefers-color-scheme: dark)").matches ?? true;
  });
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [inspectorOpen, setInspectorOpen] = useState(false);
  const [inspectorDocId, setInspectorDocId] = useState<string | null>(null);
  const [externalQuery, setExternalQuery] = useState<string | null>(null);
  const [latestCompare, setLatestCompare] = useState<CompareResponse | null>(null);
  const [toast, setToast] = useState<string | null>(null);
  const [showShortcuts, setShowShortcuts] = useState(false);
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

  const notify = useCallback((msg: string) => {
    setToast(msg);
  }, []);

  useEffect(() => {
    if (!toast) return;
    const timer = setTimeout(() => setToast(null), 2600);
    return () => clearTimeout(timer);
  }, [toast]);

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
    localStorage.setItem("reranklab_theme", darkMode ? "dark" : "light");
  }, [darkMode]);

  useEffect(() => {
    const handler = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const inEditable =
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT" ||
          target.isContentEditable);
      if (inEditable) return;

      if (e.key === "1") setActiveTab("workbench");
      else if (e.key === "2") setActiveTab("manifold");
      else if (e.key === "3") setActiveTab("benchmarks");
      else if (e.key === "4") setActiveTab("corpus");
      else if (e.key === "5") setActiveTab("api");
      else if (e.key === "?") setShowShortcuts((v) => !v);
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, []);

  const openInspectorForDoc = useCallback((docId: string) => {
    setInspectorDocId(docId);
    setInspectorOpen(true);
  }, []);

  return (
    <div className="relative flex min-h-[100dvh] flex-col bg-[var(--bg-canvas)] text-[var(--text-primary)]">
      <div className="noise-overlay pointer-events-none fixed inset-0 z-0" aria-hidden="true" />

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
              <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-emerald-500/30 bg-emerald-500/10 text-emerald-600 dark:text-emerald-400">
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

            <nav aria-label="Primary" className="hidden items-center gap-1 lg:flex">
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
                        ? "border border-[var(--border-hairline)] bg-[var(--bg-elevated)] text-[var(--text-primary)]"
                        : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                    }`}
                  >
                    <Icon
                      size={15}
                      className={
                        active
                          ? "text-emerald-600 dark:text-emerald-400"
                          : "text-[var(--text-muted)]"
                      }
                    />
                    {label}
                  </button>
                );
              })}
            </nav>
          </div>

          <div className="flex items-center gap-2">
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
              onClick={() => setShowShortcuts((v) => !v)}
              aria-label="Keyboard shortcuts"
              title="Keyboard shortcuts (?)"
              className="hidden h-9 w-9 cursor-pointer items-center justify-center rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] transition hover:text-[var(--text-primary)] sm:inline-flex"
            >
              <Keyboard size={16} />
            </button>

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

        {/* Tablet/Mobile navigation strip */}
        <div className="flex gap-1 overflow-x-auto border-t border-[var(--border-hairline)] px-4 py-2 lg:hidden">
          {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
            const active = activeTab === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => setActiveTab(id)}
                className={`inline-flex shrink-0 cursor-pointer items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium ${
                  active
                    ? "border border-emerald-500/30 bg-emerald-500/15 text-emerald-700 dark:text-emerald-400"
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
      <div className="relative z-10 border-b border-[var(--border-hairline)] bg-workbench-grid">
        <div className="mx-auto flex max-w-[1400px] flex-wrap items-end justify-between gap-4 px-4 py-6 sm:px-6">
          <div>
            <div className="font-mono text-[11px] uppercase tracking-widest text-emerald-700 dark:text-emerald-400">
              Two-Stage Retrieval Pipeline
            </div>
            <h1 className="mt-1 text-2xl font-bold tracking-tight text-[var(--text-primary)] sm:text-3xl">
              {activeTab === "workbench" && "Hybrid Search & Cross-Encoder Rerank Lab"}
              {activeTab === "manifold" && "3D Vector Embedding & Rerank Manifold"}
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
      <main
        id="main-content"
        className="relative z-10 mx-auto w-full max-w-[1400px] flex-1 px-4 py-6 sm:px-6"
      >
        {activeTab === "workbench" && (
          <SearchWorkbench
            externalQuery={externalQuery}
            onConsumeExternalQuery={() => setExternalQuery(null)}
            onInspectDoc={openInspectorForDoc}
            onNotify={notify}
            onParamsChange={setLastParams}
            onCompareUpdated={setLatestCompare}
          />
        )}
        {activeTab === "manifold" && (
          <VectorSpace3D
            query={latestCompare?.query ?? lastParams.query}
            beforeChunks={latestCompare?.before_rerank ?? []}
            afterChunks={latestCompare?.after_rerank ?? []}
            heightClass="h-[600px]"
            onInspectDoc={openInspectorForDoc}
          />
        )}
        {activeTab === "benchmarks" && <BenchmarksView onNotify={notify} />}
        {activeTab === "corpus" && (
          <CorpusView
            onIndexUpdated={refreshHealth}
            onInspectDoc={openInspectorForDoc}
            onNotify={notify}
          />
        )}
        {activeTab === "api" && <ApiView health={health} lastParams={lastParams} />}
      </main>

      {/* Footer */}
      <footer className="relative z-10 border-t border-[var(--border-hairline)] bg-[var(--bg-surface)]">
        <div className="mx-auto flex max-w-[1400px] flex-wrap items-center justify-between gap-3 px-4 py-3.5 text-xs text-[var(--text-muted)] sm:px-6">
          <span className="font-mono">
            RerankLab v0.2.0 · BM25 + {health?.vector_backend ?? "chroma"} + Cross-Encoder
          </span>
          <div className="flex items-center gap-4 font-mono">
            <a href="/docs" target="_blank" rel="noreferrer" className="hover:text-[var(--text-primary)]">
              OpenAPI /docs
            </a>
            <a href="/metrics" target="_blank" rel="noreferrer" className="hover:text-[var(--text-primary)]">
              Prometheus /metrics
            </a>
            <a
              href="https://github.com/killer1panda/hybrid-search-rag-rerank"
              target="_blank"
              rel="noreferrer"
              className="hover:text-[var(--text-primary)]"
            >
              GitHub
            </a>
          </div>
        </div>
      </footer>

      <DocumentInspectorDrawer
        open={inspectorOpen}
        initialDocId={inspectorDocId}
        onClose={() => setInspectorOpen(false)}
        onOpenCorpusTab={() => setActiveTab("corpus")}
        onSearchDoc={(q) => {
          setExternalQuery(q);
          setActiveTab("workbench");
        }}
        onNotify={notify}
      />

      {/* Keyboard Shortcuts Popover */}
      {showShortcuts && (
        <div className="surface-glass fixed bottom-14 right-6 z-50 w-64 rounded-xl border border-[var(--border-strong)] bg-[var(--bg-surface)] p-4">
          <div className="mb-2 flex items-center justify-between text-xs font-semibold text-[var(--text-primary)]">
            <span>Keyboard Shortcuts</span>
            <button
              type="button"
              aria-label="Close shortcuts"
              onClick={() => setShowShortcuts(false)}
              className="cursor-pointer text-[var(--text-muted)] hover:text-[var(--text-primary)]"
            >
              <X size={14} />
            </button>
          </div>
          <ul className="space-y-1.5 font-mono text-[11px] text-[var(--text-secondary)]">
            <li className="flex justify-between">
              <span>Focus Search</span>
              <span className="text-[var(--text-primary)]">Cmd / Ctrl + K</span>
            </li>
            <li className="flex justify-between">
              <span>Switch Tabs</span>
              <span className="text-[var(--text-primary)]">1 · 2 · 3 · 4 · 5</span>
            </li>
            <li className="flex justify-between">
              <span>Close Drawer</span>
              <span className="text-[var(--text-primary)]">Esc</span>
            </li>
            <li className="flex justify-between">
              <span>Toggle Help</span>
              <span className="text-[var(--text-primary)]">?</span>
            </li>
          </ul>
        </div>
      )}

      {/* Toast Region */}
      {toast && (
        <div
          role="status"
          aria-live="polite"
          className="fixed bottom-5 left-1/2 z-50 flex -translate-x-1/2 items-center gap-2 rounded-xl border border-emerald-500/40 bg-[var(--bg-surface)] px-4 py-2.5 text-xs font-medium text-[var(--text-primary)] shadow-xl"
        >
          <CheckCircle size={15} weight="fill" className="text-emerald-500" />
          <span>{toast}</span>
        </div>
      )}
    </div>
  );
}
