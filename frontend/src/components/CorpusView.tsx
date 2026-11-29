import { useEffect, useState } from "react";
import {
  ArrowsClockwise,
  CaretRight,
  CheckCircle,
  Database,
  FileText,
  Plus,
  UploadSimple,
  WarningCircle,
} from "@phosphor-icons/react";
import { api } from "../api";
import type { DocumentSummary } from "../types";

export function CorpusView({
  onIndexUpdated,
  onInspectDoc,
}: {
  onIndexUpdated: () => void;
  onInspectDoc: (docId: string) => void;
}) {
  const [docs, setDocs] = useState<DocumentSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [filter, setFilter] = useState("");
  const [title, setTitle] = useState("");
  const [category, setCategory] = useState("engineering");
  const [content, setContent] = useState("");
  const [submitting, setSubmitting] = useState(false);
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

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const text = typeof reader.result === "string" ? reader.result : "";
      if (!title) {
        setTitle(file.name.replace(/\.(md|txt)$/i, "").replace(/[-_]/g, " "));
      }
      setContent(text);
    };
    reader.readAsText(file);
  };

  const handleIngest = async (e: React.FormEvent) => {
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

  const filteredDocs = docs.filter(
    (d) =>
      d.title.toLowerCase().includes(filter.toLowerCase()) ||
      d.category.toLowerCase().includes(filter.toLowerCase()) ||
      d.doc_id.toLowerCase().includes(filter.toLowerCase())
  );

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      {/* Document Inventory */}
      <section className="rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-5 lg:col-span-7">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--border-hairline)] pb-4">
          <div className="flex items-center gap-2">
            <Database size={18} className="text-emerald-400" />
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

        <div className="mt-4">
          <input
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
                <div
                  key={i}
                  className="h-12 animate-pulse rounded-lg bg-[var(--bg-elevated)]"
                />
              ))}
            </div>
          ) : filteredDocs.length === 0 ? (
            <div className="rounded-xl border border-dashed border-[var(--border-hairline)] p-8 text-center text-sm text-[var(--text-muted)]">
              No indexed documents match "{filter}".
            </div>
          ) : (
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-[var(--border-hairline)] text-[var(--text-muted)]">
                  <th className="py-2 pr-3 font-medium">Document</th>
                  <th className="py-2 px-2 font-medium">Category</th>
                  <th className="py-2 pl-2 text-right font-medium">Chunks</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-hairline)]">
                {filteredDocs.map((d) => (
                  <tr
                    key={d.doc_id}
                    onClick={() => onInspectDoc(d.doc_id)}
                    className="cursor-pointer transition hover:bg-[var(--bg-elevated)]/60"
                  >
                    <td className="py-2.5 pr-3">
                      <div className="flex items-center gap-2">
                        <FileText size={14} className="shrink-0 text-sky-400" />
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
                    <td className="py-2.5 pl-2 text-right font-mono font-semibold text-[var(--text-primary)]">
                      <span className="inline-flex items-center gap-1.5">
                        {d.chunk_count}
                        <CaretRight size={12} className="text-[var(--text-muted)]" />
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </section>

      {/* Live Document Ingest Form */}
      <section className="rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-5 lg:col-span-5">
        <div className="border-b border-[var(--border-hairline)] pb-4">
          <h2 className="text-base font-semibold text-[var(--text-primary)]">
            Ingest Markdown Document
          </h2>
          <p className="text-xs text-[var(--text-muted)]">
            Splits on Markdown headers, embeds with bge-small, and indexes into BM25 + vector store.
          </p>
        </div>

        <form onSubmit={(e) => void handleIngest(e)} className="mt-4 space-y-4">
          <div>
            <label
              htmlFor="ingest-title"
              className="block text-xs font-medium text-[var(--text-secondary)]"
            >
              Document Title
            </label>
            <input
              id="ingest-title"
              type="text"
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              placeholder="e.g. Kafka Consumer Lag Runbook"
              className="mt-1.5 w-full rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-elevated)] px-3.5 py-2.5 text-sm text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-emerald-500 focus:outline-none"
            />
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label
                htmlFor="ingest-category"
                className="block text-xs font-medium text-[var(--text-secondary)]"
              >
                Category Metadata
              </label>
              <input
                id="ingest-category"
                type="text"
                value={category}
                onChange={(e) => setCategory(e.target.value)}
                placeholder="databases"
                className="mt-1.5 w-full rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-elevated)] px-3.5 py-2 text-sm text-[var(--text-primary)] focus:border-emerald-500 focus:outline-none"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-[var(--text-secondary)]">
                Load File (.md / .txt)
              </label>
              <label className="mt-1.5 flex cursor-pointer items-center justify-center gap-1.5 rounded-xl border border-dashed border-[var(--border-strong)] bg-[var(--bg-elevated)] px-3 py-2 text-xs font-medium text-[var(--text-secondary)] transition hover:border-emerald-500/50 hover:text-[var(--text-primary)]">
                <UploadSimple size={14} />
                Choose file
                <input
                  type="file"
                  accept=".md,.txt,text/markdown,text/plain"
                  onChange={handleFileUpload}
                  className="hidden"
                />
              </label>
            </div>
          </div>

          <div>
            <label
              htmlFor="ingest-content"
              className="block text-xs font-medium text-[var(--text-secondary)]"
            >
              Markdown Content
            </label>
            <textarea
              id="ingest-content"
              rows={8}
              value={content}
              onChange={(e) => setContent(e.target.value)}
              placeholder={"## Section Heading\nPaste technical documentation or runbook notes here..."}
              className="mt-1.5 w-full rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-elevated)] p-3.5 font-mono text-xs leading-relaxed text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-emerald-500 focus:outline-none"
            />
          </div>

          {statusMsg && (
            <div
              role="status"
              className={`flex items-start gap-2 rounded-xl border px-3.5 py-2.5 text-xs ${
                statusMsg.type === "ok"
                  ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                  : "border-rose-500/30 bg-rose-500/10 text-rose-300"
              }`}
            >
              {statusMsg.type === "ok" ? (
                <CheckCircle size={16} className="shrink-0 mt-0.5" />
              ) : (
                <WarningCircle size={16} className="shrink-0 mt-0.5" />
              )}
              <span>{statusMsg.text}</span>
            </div>
          )}

          <button
            type="submit"
            disabled={submitting}
            className="inline-flex w-full cursor-pointer items-center justify-center gap-2 rounded-xl bg-emerald-500 px-4 py-2.5 text-sm font-semibold text-zinc-950 transition hover:bg-emerald-400 active:translate-y-[1px] disabled:opacity-60"
          >
            <Plus size={16} weight="bold" />
            {submitting ? "Chunking & Indexing..." : "Ingest into Hybrid Index"}
          </button>
        </form>
      </section>
    </div>
  );
}
