import { useEffect, useState } from "react";
import {
  ArrowsClockwise,
  ArrowsDownUp,
  CaretRight,
  CheckCircle,
  Database,
  FileText,
  Globe,
  Plus,
  Trash,
  UploadSimple,
  WarningCircle,
} from "@phosphor-icons/react";
import { api } from "../api";
import type { DocumentSummary } from "../types";

type IngestTab = "markdown" | "file" | "url";
type SortField = "title" | "category" | "chunk_count";

export function CorpusView({
  onIndexUpdated,
  onInspectDoc,
  onNotify,
}: {
  onIndexUpdated: () => void;
  onInspectDoc: (docId: string) => void;
  onNotify: (msg: string) => void;
}) {
  const [docs, setDocs] = useState<DocumentSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [filter, setFilter] = useState("");
  const [catFilter, setCatFilter] = useState<string>("");
  const [sortField, setSortField] = useState<SortField>("title");
  const [sortAsc, setSortAsc] = useState(true);

  const [ingestTab, setIngestTab] = useState<IngestTab>("markdown");
  const [title, setTitle] = useState("");
  const [category, setCategory] = useState("engineering");
  const [content, setContent] = useState("");
  const [remoteUrl, setRemoteUrl] = useState("");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [chunkSize, setChunkSize] = useState(650);
  const [chunkOverlap, setChunkOverlap] = useState(90);

  const [submitting, setSubmitting] = useState(false);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [statusMsg, setStatusMsg] = useState<{ type: "ok" | "err"; text: string } | null>(null);

  const loadDocs = async () => {
    setLoading(true);
    try {
      const list = await api.documents();
      setDocs(list);
    } catch (err) {
      setStatusMsg({
        type: "err",
        text: err instanceof Error ? err.message : "Failed to load documents",
      });
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadDocs();
  }, []);

  const categoryCounts = docs.reduce<Record<string, number>>((acc, d) => {
    acc[d.category] = (acc[d.category] || 0) + 1;
    return acc;
  }, {});

  const toggleSort = (field: SortField) => {
    if (sortField === field) {
      setSortAsc((v) => !v);
    } else {
      setSortField(field);
      setSortAsc(true);
    }
  };

  const handleIngestMarkdown = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!title.trim() || !content.trim()) {
      setStatusMsg({ type: "err", text: "Document title and Markdown content are required." });
      return;
    }
    setSubmitting(true);
    setStatusMsg(null);
    try {
      const res = await api.ingestDocument({
        title: title.trim(),
        category: category.trim() || "general",
        source: "ui-ingest",
        content: content.trim(),
        chunk_size: chunkSize,
        chunk_overlap: chunkOverlap,
      });
      setStatusMsg({
        type: "ok",
        text: `Indexed ${res.chunks_indexed} chunk(s) for "${title.trim()}" in ${res.elapsed_ms} ms.`,
      });
      setTitle("");
      setContent("");
      await loadDocs();
      onIndexUpdated();
    } catch (err) {
      setStatusMsg({
        type: "err",
        text: err instanceof Error ? err.message : "Ingestion failed",
      });
    } finally {
      setSubmitting(false);
    }
  };

  const handleIngestFile = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedFile) {
      setStatusMsg({ type: "err", text: "Select a .md or .txt file to upload." });
      return;
    }
    setSubmitting(true);
    setStatusMsg(null);
    try {
      const res = await api.ingestFile(selectedFile, title, category);
      setStatusMsg({
        type: "ok",
        text: `Streamed & indexed ${res.chunks_indexed} chunk(s) from ${selectedFile.name} in ${res.elapsed_ms} ms.`,
      });
      setSelectedFile(null);
      setTitle("");
      await loadDocs();
      onIndexUpdated();
    } catch (err) {
      setStatusMsg({
        type: "err",
        text: err instanceof Error ? err.message : "File upload failed",
      });
    } finally {
      setSubmitting(false);
    }
  };

  const handleIngestUrl = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!remoteUrl.trim()) {
      setStatusMsg({ type: "err", text: "Enter a public http:// or https:// document URL." });
      return;
    }
    setSubmitting(true);
    setStatusMsg(null);
    try {
      const res = await api.ingestUrl({
        url: remoteUrl.trim(),
        title: title.trim() || undefined,
        category: category.trim() || "web",
        chunk_size: chunkSize,
        chunk_overlap: chunkOverlap,
      });
      setStatusMsg({
        type: "ok",
        text: `Fetched & indexed ${res.chunks_indexed} chunk(s) in ${res.elapsed_ms} ms.`,
      });
      setRemoteUrl("");
      setTitle("");
      await loadDocs();
      onIndexUpdated();
    } catch (err) {
      setStatusMsg({
        type: "err",
        text: err instanceof Error ? err.message : "URL ingestion failed",
      });
    } finally {
      setSubmitting(false);
    }
  };

  const handleDelete = async (docId: string) => {
    try {
      const res = await api.deleteDocument(docId);
      setConfirmDeleteId(null);
      onNotify(`Deleted ${res.doc_id} (${res.chunks_removed} chunks)`);
      await loadDocs();
      onIndexUpdated();
    } catch (err) {
      setStatusMsg({
        type: "err",
        text: err instanceof Error ? err.message : "Delete failed",
      });
    }
  };

  const handleReindexSample = async () => {
    setSubmitting(true);
    setStatusMsg(null);
    try {
      const res = await api.reingestSample();
      setStatusMsg({
        type: "ok",
        text: `Re-indexed ${res.documents_processed} documents (${res.chunks_indexed} chunks) in ${res.elapsed_ms} ms.`,
      });
      await loadDocs();
      onIndexUpdated();
    } catch (err) {
      setStatusMsg({
        type: "err",
        text: err instanceof Error ? err.message : "Sample re-index failed",
      });
    } finally {
      setSubmitting(false);
    }
  };

  const filteredDocs = docs
    .filter((d) => {
      if (catFilter && d.category !== catFilter) return false;
      const q = filter.toLowerCase();
      return (
        d.title.toLowerCase().includes(q) ||
        d.category.toLowerCase().includes(q) ||
        d.doc_id.toLowerCase().includes(q)
      );
    })
    .sort((a, b) => {
      const dir = sortAsc ? 1 : -1;
      if (sortField === "chunk_count") return (a.chunk_count - b.chunk_count) * dir;
      return a[sortField].localeCompare(b[sortField]) * dir;
    });

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      {/* Document Inventory */}
      <section className="rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-5 lg:col-span-7">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--border-hairline)] pb-4">
          <div className="flex items-center gap-2">
            <Database size={18} className="text-emerald-600 dark:text-emerald-400" />
            <div>
              <h2 className="text-base font-semibold text-[var(--text-primary)]">
                Indexed Knowledge Base
              </h2>
              <p className="text-xs text-[var(--text-muted)]">
                {docs.length} documents synced across BM25 and dense vector store
              </p>
            </div>
          </div>

          <button
            type="button"
            disabled={submitting}
            onClick={() => void handleReindexSample()}
            className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-elevated)] px-3 py-1.5 text-xs font-medium text-[var(--text-secondary)] transition hover:text-[var(--text-primary)] disabled:opacity-50"
          >
            <ArrowsClockwise size={14} />
            Reset Sample Corpus
          </button>
        </div>

        {/* Category Summary Chips */}
        <div className="mt-3.5 flex flex-wrap gap-1.5">
          <button
            type="button"
            onClick={() => setCatFilter("")}
            className={`cursor-pointer rounded-md px-2 py-1 font-mono text-[11px] transition ${
              catFilter === ""
                ? "bg-emerald-500 text-zinc-950 font-semibold"
                : "border border-[var(--border-hairline)] bg-[var(--bg-elevated)] text-[var(--text-secondary)]"
            }`}
          >
            all ({docs.length})
          </button>
          {Object.entries(categoryCounts)
            .sort(([a], [b]) => a.localeCompare(b))
            .map(([cat, count]) => (
              <button
                key={cat}
                type="button"
                onClick={() => setCatFilter(cat === catFilter ? "" : cat)}
                className={`cursor-pointer rounded-md px-2 py-1 font-mono text-[11px] transition ${
                  catFilter === cat
                    ? "bg-emerald-500 text-zinc-950 font-semibold"
                    : "border border-[var(--border-hairline)] bg-[var(--bg-elevated)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                {cat} ({count})
              </button>
            ))}
        </div>

        <div className="mt-3.5">
          <input
            id="corpus-filter"
            name="corpus_filter"
            type="text"
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
            placeholder="Filter documents by title, doc_id, or category..."
            className="w-full rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-elevated)] px-3.5 py-2 text-sm text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-emerald-500 focus:outline-none"
          />
        </div>

        <div className="mt-4 max-h-[540px] overflow-y-auto">
          {loading ? (
            <div className="space-y-2.5">
              {[1, 2, 3, 4].map((i) => (
                <div key={i} className="h-12 animate-pulse rounded-lg bg-[var(--bg-elevated)]" />
              ))}
            </div>
          ) : filteredDocs.length === 0 ? (
            <div className="rounded-xl border border-dashed border-[var(--border-hairline)] p-8 text-center text-sm text-[var(--text-muted)]">
              <p>No indexed documents match your current filter.</p>
              <button
                type="button"
                onClick={() => {
                  setFilter("");
                  setCatFilter("");
                }}
                className="mt-2 cursor-pointer text-xs font-medium text-emerald-600 dark:text-emerald-400 hover:underline"
              >
                Clear filters
              </button>
            </div>
          ) : (
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-[var(--border-hairline)] text-[var(--text-muted)]">
                  <th className="py-2 pr-3 font-medium">
                    <button
                      type="button"
                      onClick={() => toggleSort("title")}
                      className="inline-flex cursor-pointer items-center gap-1 hover:text-[var(--text-primary)]"
                    >
                      Document <ArrowsDownUp size={11} />
                    </button>
                  </th>
                  <th className="py-2 px-2 font-medium">
                    <button
                      type="button"
                      onClick={() => toggleSort("category")}
                      className="inline-flex cursor-pointer items-center gap-1 hover:text-[var(--text-primary)]"
                    >
                      Category <ArrowsDownUp size={11} />
                    </button>
                  </th>
                  <th className="py-2 px-2 text-right font-medium">
                    <button
                      type="button"
                      onClick={() => toggleSort("chunk_count")}
                      className="inline-flex cursor-pointer items-center gap-1 hover:text-[var(--text-primary)]"
                    >
                      Chunks <ArrowsDownUp size={11} />
                    </button>
                  </th>
                  <th className="py-2 pl-2 text-right font-medium">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-hairline)]">
                {filteredDocs.map((d) => (
                  <tr key={d.doc_id} className="transition hover:bg-[var(--bg-elevated)]/60">
                    <td
                      onClick={() => onInspectDoc(d.doc_id)}
                      className="cursor-pointer py-2.5 pr-3"
                    >
                      <div className="flex items-center gap-2">
                        <FileText size={14} className="shrink-0 text-sky-600 dark:text-sky-400" />
                        <div>
                          <div className="font-medium text-[var(--text-primary)]">{d.title}</div>
                          <div className="font-mono text-[11px] text-[var(--text-muted)]">
                            {d.doc_id}
                          </div>
                        </div>
                      </div>
                    </td>
                    <td className="py-2.5 px-2">
                      <span className="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-elevated)] px-2 py-0.5 font-mono text-[11px] text-[var(--text-secondary)]">
                        {d.category}
                      </span>
                    </td>
                    <td
                      onClick={() => onInspectDoc(d.doc_id)}
                      className="cursor-pointer py-2.5 px-2 text-right font-mono font-semibold text-[var(--text-primary)]"
                    >
                      <span className="inline-flex items-center gap-1">
                        {d.chunk_count}
                        <CaretRight size={12} className="text-[var(--text-muted)]" />
                      </span>
                    </td>
                    <td className="py-2.5 pl-2 text-right">
                      {confirmDeleteId === d.doc_id ? (
                        <div className="inline-flex items-center gap-1">
                          <button
                            type="button"
                            onClick={() => void handleDelete(d.doc_id)}
                            className="cursor-pointer rounded bg-rose-500 px-2 py-0.5 font-mono text-[10px] font-semibold text-white"
                          >
                            Confirm
                          </button>
                          <button
                            type="button"
                            onClick={() => setConfirmDeleteId(null)}
                            className="cursor-pointer rounded border border-[var(--border-hairline)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--text-muted)]"
                          >
                            Cancel
                          </button>
                        </div>
                      ) : (
                        <button
                          type="button"
                          aria-label={`Delete ${d.doc_id}`}
                          onClick={() => setConfirmDeleteId(d.doc_id)}
                          className="cursor-pointer rounded p-1 text-[var(--text-muted)] hover:bg-rose-500/10 hover:text-rose-500"
                        >
                          <Trash size={14} />
                        </button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </section>

      {/* Multi-Mode Document Ingestion Panel */}
      <section className="rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-5 lg:col-span-5">
        <div className="border-b border-[var(--border-hairline)] pb-4">
          <h2 className="text-base font-semibold text-[var(--text-primary)]">
            Ingest Knowledge Source
          </h2>
          <p className="text-xs text-[var(--text-muted)]">
            Chunks on headers, skips unchanged SHA-256 docs, and updates BM25 + vector store.
          </p>

          <div className="mt-3 grid grid-cols-3 gap-1 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-elevated)] p-1 font-mono text-xs">
            {(
              [
                ["markdown", "Markdown"],
                ["file", "Upload File"],
                ["url", "Public URL"],
              ] as const
            ).map(([t, label]) => (
              <button
                key={t}
                type="button"
                onClick={() => setIngestTab(t)}
                className={`cursor-pointer rounded-lg py-1.5 font-medium transition ${
                  ingestTab === t
                    ? "bg-emerald-500 text-zinc-950"
                    : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <div className="mt-4 space-y-4">
          <div className="grid grid-cols-2 gap-3">
            <div>
              <label
                htmlFor="ingest-title"
                className="block text-xs font-medium text-[var(--text-secondary)]"
              >
                Title {ingestTab !== "markdown" && "(optional)"}
              </label>
              <input
                id="ingest-title"
                name="title"
                type="text"
                value={title}
                onChange={(e) => setTitle(e.target.value)}
                placeholder="e.g. Kafka Consumer Lag Runbook"
                className="mt-1.5 w-full rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-elevated)] px-3 py-2 text-sm text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-emerald-500 focus:outline-none"
              />
            </div>

            <div>
              <label
                htmlFor="ingest-category"
                className="block text-xs font-medium text-[var(--text-secondary)]"
              >
                Category Metadata
              </label>
              <input
                id="ingest-category"
                name="category"
                type="text"
                value={category}
                onChange={(e) => setCategory(e.target.value)}
                placeholder="databases"
                className="mt-1.5 w-full rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-elevated)] px-3 py-2 text-sm text-[var(--text-primary)] focus:border-emerald-500 focus:outline-none"
              />
            </div>
          </div>

          {ingestTab !== "file" && (
            <div className="grid grid-cols-2 gap-3">
              <div>
                <label
                  htmlFor="ingest-chunk-size"
                  className="block text-xs font-medium text-[var(--text-secondary)]"
                >
                  Chunk Size (chars)
                </label>
                <input
                  id="ingest-chunk-size"
                  name="chunk_size"
                  type="number"
                  min={150}
                  max={4000}
                  value={chunkSize}
                  onChange={(e) => setChunkSize(Number(e.target.value))}
                  className="mt-1.5 w-full rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-elevated)] px-3 py-2 font-mono text-xs text-[var(--text-primary)] focus:border-emerald-500 focus:outline-none"
                />
              </div>
              <div>
                <label
                  htmlFor="ingest-chunk-overlap"
                  className="block text-xs font-medium text-[var(--text-secondary)]"
                >
                  Overlap (chars)
                </label>
                <input
                  id="ingest-chunk-overlap"
                  name="chunk_overlap"
                  type="number"
                  min={0}
                  max={1000}
                  value={chunkOverlap}
                  onChange={(e) => setChunkOverlap(Number(e.target.value))}
                  className="mt-1.5 w-full rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-elevated)] px-3 py-2 font-mono text-xs text-[var(--text-primary)] focus:border-emerald-500 focus:outline-none"
                />
              </div>
            </div>
          )}

          {ingestTab === "markdown" && (
            <form onSubmit={(e) => void handleIngestMarkdown(e)} className="space-y-4">
              <div>
                <label
                  htmlFor="ingest-content"
                  className="block text-xs font-medium text-[var(--text-secondary)]"
                >
                  Markdown Content
                </label>
                <textarea
                  id="ingest-content"
                  name="content"
                  rows={7}
                  value={content}
                  onChange={(e) => setContent(e.target.value)}
                  placeholder={"## Section Heading\nPaste technical documentation or runbook notes here..."}
                  className="mt-1.5 w-full rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-elevated)] p-3.5 font-mono text-xs leading-relaxed text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-emerald-500 focus:outline-none"
                />
              </div>
              <button
                type="submit"
                disabled={submitting}
                className="inline-flex w-full cursor-pointer items-center justify-center gap-2 rounded-xl bg-emerald-500 px-4 py-2.5 text-sm font-semibold text-zinc-950 transition hover:bg-emerald-400 active:translate-y-[1px] disabled:opacity-60"
              >
                <Plus size={16} weight="bold" />
                {submitting ? "Chunking & Indexing..." : "Ingest Markdown"}
              </button>
            </form>
          )}

          {ingestTab === "file" && (
            <form onSubmit={(e) => void handleIngestFile(e)} className="space-y-4">
              <label
                htmlFor="ingest-file-input"
                className="flex cursor-pointer flex-col items-center justify-center gap-2 rounded-xl border border-dashed border-[var(--border-strong)] bg-[var(--bg-elevated)] p-8 text-center transition hover:border-emerald-500/50"
              >
                <UploadSimple size={24} className="text-emerald-600 dark:text-emerald-400" />
                <div className="text-sm font-medium text-[var(--text-primary)]">
                  {selectedFile ? selectedFile.name : "Choose a .md or .txt file"}
                </div>
                <div className="text-xs text-[var(--text-muted)]">
                  Streamed via 64 KiB chunks (max 5 MiB)
                </div>
                <input
                  id="ingest-file-input"
                  name="file"
                  type="file"
                  accept=".md,.txt,.markdown,text/markdown,text/plain"
                  onChange={(e) => setSelectedFile(e.target.files?.[0] ?? null)}
                  className="hidden"
                />
              </label>

              <button
                type="submit"
                disabled={submitting || !selectedFile}
                className="inline-flex w-full cursor-pointer items-center justify-center gap-2 rounded-xl bg-emerald-500 px-4 py-2.5 text-sm font-semibold text-zinc-950 transition hover:bg-emerald-400 disabled:opacity-60"
              >
                <UploadSimple size={16} weight="bold" />
                {submitting ? "Uploading & Indexing..." : "Upload & Index File"}
              </button>
            </form>
          )}

          {ingestTab === "url" && (
            <form onSubmit={(e) => void handleIngestUrl(e)} className="space-y-4">
              <div>
                <label
                  htmlFor="ingest-url-input"
                  className="block text-xs font-medium text-[var(--text-secondary)]"
                >
                  Public Document URL
                </label>
                <div className="relative mt-1.5">
                  <Globe
                    size={16}
                    className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-[var(--text-muted)]"
                  />
                  <input
                    id="ingest-url-input"
                    name="url"
                    type="url"
                    value={remoteUrl}
                    onChange={(e) => setRemoteUrl(e.target.value)}
                    placeholder="https://raw.githubusercontent.com/.../README.md"
                    className="w-full rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-elevated)] py-2.5 pl-9 pr-3 font-mono text-xs text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-emerald-500 focus:outline-none"
                  />
                </div>
                <p className="mt-1.5 text-[11px] text-[var(--text-muted)]">
                  Protected by SSRF validation: private networks, loopback, and metadata IPs are blocked.
                </p>
              </div>

              <button
                type="submit"
                disabled={submitting}
                className="inline-flex w-full cursor-pointer items-center justify-center gap-2 rounded-xl bg-emerald-500 px-4 py-2.5 text-sm font-semibold text-zinc-950 transition hover:bg-emerald-400 disabled:opacity-60"
              >
                <Globe size={16} weight="bold" />
                {submitting ? "Fetching & Indexing..." : "Fetch & Index URL"}
              </button>
            </form>
          )}

          {statusMsg && (
            <div
              role="status"
              className={`flex items-start gap-2 rounded-xl border px-3.5 py-2.5 text-xs ${
                statusMsg.type === "ok"
                  ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300"
                  : "border-rose-500/30 bg-rose-500/10 text-rose-700 dark:text-rose-300"
              }`}
            >
              {statusMsg.type === "ok" ? (
                <CheckCircle size={16} className="mt-0.5 shrink-0" />
              ) : (
                <WarningCircle size={16} className="mt-0.5 shrink-0" />
              )}
              <span>{statusMsg.text}</span>
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
