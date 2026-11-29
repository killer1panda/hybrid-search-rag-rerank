import { useEffect, useRef, useState } from "react";
import {
  ArrowLeft,
  CaretRight,
  Copy,
  Database,
  FileText,
  MagnifyingGlass,
  Sparkle,
  WarningCircle,
  X,
} from "@phosphor-icons/react";
import { api } from "../api";
import type { DocumentDetail, DocumentSummary } from "../types";
import { RichText } from "./RichText";

export function DocumentInspectorDrawer({
  open,
  initialDocId,
  onClose,
  onOpenCorpusTab,
  onSearchDoc,
  onNotify,
}: {
  open: boolean;
  initialDocId: string | null;
  onClose: () => void;
  onOpenCorpusTab?: () => void;
  onSearchDoc?: (query: string) => void;
  onNotify?: (msg: string) => void;
}) {
  const [docs, setDocs] = useState<DocumentSummary[]>([]);
  const [listLoading, setListLoading] = useState(false);
  const [filter, setFilter] = useState("");
  const [chunkFilter, setChunkFilter] = useState("");
  const [selectedDoc, setSelectedDoc] = useState<DocumentDetail | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const closeBtnRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!open) return;
    setError(null);
    setListLoading(true);
    setTimeout(() => closeBtnRef.current?.focus(), 20);
    api
      .documents()
      .then(setDocs)
      .catch((err) =>
        setError(err instanceof Error ? err.message : "Failed to load indexed documents")
      )
      .finally(() => setListLoading(false));
  }, [open]);

  const inspectDoc = async (docId: string) => {
    setDetailLoading(true);
    setChunkFilter("");
    setError(null);
    try {
      const detail = await api.documentDetail(docId);
      setSelectedDoc(detail);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load document chunks");
    } finally {
      setDetailLoading(false);
    }
  };

  useEffect(() => {
    if (!open) {
      setSelectedDoc(null);
      return;
    }
    if (initialDocId) {
      void inspectDoc(initialDocId);
    } else {
      setSelectedDoc(null);
    }
  }, [open, initialDocId]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  const copyRawMarkdown = async (docId: string) => {
    try {
      const raw = await api.rawDocument(docId);
      await navigator.clipboard.writeText(raw);
      onNotify?.(`Copied Markdown for ${docId}`);
    } catch {
      onNotify?.("Failed to copy Markdown");
    }
  };

  const filteredDocs = docs.filter(
    (d) =>
      d.title.toLowerCase().includes(filter.toLowerCase()) ||
      d.category.toLowerCase().includes(filter.toLowerCase()) ||
      d.doc_id.toLowerCase().includes(filter.toLowerCase())
  );

  const filteredChunks = (selectedDoc?.chunks ?? []).filter((c) => {
    if (!chunkFilter.trim()) return true;
    const q = chunkFilter.toLowerCase();
    return (
      c.section.toLowerCase().includes(q) ||
      c.content.toLowerCase().includes(q) ||
      c.chunk_id.toLowerCase().includes(q)
    );
  });

  return (
    <div className="fixed inset-0 z-50 flex justify-end">
      <div
        className="fixed inset-0 bg-black/60 backdrop-blur-[2px]"
        onClick={onClose}
        aria-hidden="true"
      />

      <aside
        role="dialog"
        aria-modal="true"
        aria-label="Indexed Document Inspector"
        className="relative z-10 flex h-full w-full max-w-2xl flex-col border-l border-[var(--border-hairline)] bg-[var(--bg-canvas)] shadow-2xl"
      >
        {/* Drawer Header */}
        <div className="flex items-center justify-between gap-3 border-b border-[var(--border-hairline)] bg-[var(--bg-surface)] px-5 py-4">
          <div className="flex min-w-0 items-center gap-2.5">
            {selectedDoc ? (
              <button
                type="button"
                onClick={() => setSelectedDoc(null)}
                className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-elevated)] px-2.5 py-1.5 text-xs font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              >
                <ArrowLeft size={14} />
                All Docs
              </button>
            ) : (
              <Database size={18} className="shrink-0 text-emerald-600 dark:text-emerald-400" />
            )}
            <div className="min-w-0">
              <h2 className="truncate text-sm font-semibold text-[var(--text-primary)]">
                {selectedDoc ? selectedDoc.title : `Indexed Corpus (${docs.length} documents)`}
              </h2>
              <p className="truncate font-mono text-[11px] text-[var(--text-muted)]">
                {selectedDoc
                  ? `${selectedDoc.doc_id} · ${selectedDoc.chunk_count} chunks · ${selectedDoc.source}`
                  : "Select any document to inspect its parsed chunks & metadata"}
              </p>
            </div>
          </div>

          <button
            ref={closeBtnRef}
            type="button"
            onClick={onClose}
            aria-label="Close document inspector"
            className="inline-flex h-8 w-8 shrink-0 cursor-pointer items-center justify-center rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-elevated)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
          >
            <X size={16} />
          </button>
        </div>

        {/* Drawer Body */}
        <div className="flex-1 overflow-y-auto p-5">
          {error && (
            <div
              role="alert"
              className="mb-4 flex items-center gap-2 rounded-xl border border-rose-500/30 bg-rose-500/10 px-3.5 py-2.5 text-xs text-rose-600 dark:text-rose-300"
            >
              <WarningCircle size={16} />
              <span>{error}</span>
            </div>
          )}

          {detailLoading ? (
            <div className="space-y-3">
              {[1, 2, 3].map((i) => (
                <div
                  key={i}
                  className="h-28 animate-pulse rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
                />
              ))}
            </div>
          ) : selectedDoc ? (
            <div className="space-y-3.5">
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3.5 py-2.5 font-mono text-xs">
                <div className="flex items-center gap-2">
                  <span className="rounded bg-emerald-500/15 px-2 py-0.5 text-emerald-700 dark:text-emerald-400">
                    {selectedDoc.category}
                  </span>
                  <span className="text-[var(--text-muted)]">
                    {selectedDoc.chunk_count} chunks
                  </span>
                </div>

                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => void copyRawMarkdown(selectedDoc.doc_id)}
                    className="inline-flex cursor-pointer items-center gap-1 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-elevated)] px-2 py-1 text-[11px] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                  >
                    <Copy size={12} />
                    Copy MD
                  </button>
                  {onSearchDoc && (
                    <button
                      type="button"
                      onClick={() => {
                        onSearchDoc(selectedDoc.title);
                        onClose();
                      }}
                      className="inline-flex cursor-pointer items-center gap-1 rounded-md bg-emerald-500/15 px-2 py-1 text-[11px] font-semibold text-emerald-700 dark:text-emerald-400 hover:bg-emerald-500/25"
                    >
                      <Sparkle size={12} weight="fill" />
                      Query Doc
                    </button>
                  )}
                </div>
              </div>

              {selectedDoc.chunks.length > 2 && (
                <input
                  id="drawer-chunk-filter"
                  name="drawer_chunk_filter"
                  type="text"
                  value={chunkFilter}
                  onChange={(e) => setChunkFilter(e.target.value)}
                  placeholder="Filter chunks within this document..."
                  className="w-full rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3.5 py-2 text-xs text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-emerald-500 focus:outline-none"
                />
              )}

              {filteredChunks.map((chunk) => (
                <article
                  key={chunk.chunk_id}
                  className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-4"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex min-w-0 items-center gap-2">
                      <span className="rounded bg-[var(--bg-elevated)] px-1.5 py-0.5 font-mono text-[11px] font-semibold text-emerald-700 dark:text-emerald-400">
                        #{chunk.chunk_index}
                      </span>
                      <span className="truncate text-xs font-semibold text-sky-700 dark:text-sky-400">
                        {chunk.section || "Body"}
                      </span>
                    </div>
                    <span className="font-mono text-[11px] text-[var(--text-muted)]">
                      {chunk.content.length} chars · {chunk.chunk_id}
                    </span>
                  </div>
                  <p className="mt-2.5 text-[13.5px] leading-relaxed text-[var(--text-secondary)]">
                    <RichText text={chunk.content} />
                  </p>
                </article>
              ))}
            </div>
          ) : (
            <div className="space-y-4">
              <div className="relative">
                <MagnifyingGlass
                  size={15}
                  className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-[var(--text-muted)]"
                />
                <input
                  id="drawer-doc-filter"
                  name="drawer-doc-filter"
                  type="text"
                  value={filter}
                  onChange={(e) => setFilter(e.target.value)}
                  placeholder="Filter indexed documents by title, id, or category..."
                  className="w-full rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] py-2.5 pl-9 pr-3 text-sm text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-emerald-500 focus:outline-none"
                />
              </div>

              {listLoading ? (
                <div className="space-y-2.5">
                  {[1, 2, 3, 4, 5].map((i) => (
                    <div
                      key={i}
                      className="h-14 animate-pulse rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
                    />
                  ))}
                </div>
              ) : filteredDocs.length === 0 ? (
                <div className="rounded-xl border border-dashed border-[var(--border-hairline)] p-8 text-center text-sm text-[var(--text-muted)]">
                  No documents match "{filter}".
                </div>
              ) : (
                <div className="space-y-2">
                  {filteredDocs.map((d) => (
                    <button
                      key={d.doc_id}
                      type="button"
                      onClick={() => void inspectDoc(d.doc_id)}
                      className="flex w-full cursor-pointer items-center justify-between gap-3 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-4 py-3 text-left transition hover:border-emerald-500/40 hover:bg-[var(--bg-elevated)]/60"
                    >
                      <div className="flex min-w-0 items-center gap-3">
                        <FileText size={16} className="shrink-0 text-sky-600 dark:text-sky-400" />
                        <div className="min-w-0">
                          <div className="truncate text-sm font-medium text-[var(--text-primary)]">
                            {d.title}
                          </div>
                          <div className="flex items-center gap-2 font-mono text-[11px] text-[var(--text-muted)]">
                            <span className="truncate">{d.doc_id}</span>
                            <span>·</span>
                            <span className="text-emerald-700 dark:text-emerald-400">
                              {d.category}
                            </span>
                          </div>
                        </div>
                      </div>
                      <div className="flex shrink-0 items-center gap-2 font-mono text-xs text-[var(--text-secondary)]">
                        <span>{d.chunk_count} chunks</span>
                        <CaretRight size={14} className="text-[var(--text-muted)]" />
                      </div>
                    </button>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>

        {/* Drawer Footer */}
        {onOpenCorpusTab && (
          <div className="flex items-center justify-between border-t border-[var(--border-hairline)] bg-[var(--bg-surface)] px-5 py-3 text-xs">
            <span className="text-[var(--text-muted)]">Want to add or upload a Markdown doc?</span>
            <button
              type="button"
              onClick={() => {
                onClose();
                onOpenCorpusTab();
              }}
              className="cursor-pointer font-medium text-emerald-700 hover:text-emerald-600 dark:text-emerald-400 dark:hover:text-emerald-300"
            >
              Open Corpus &amp; Ingest →
            </button>
          </div>
        )}
      </aside>
    </div>
  );
}
