function HighlightText({ text, terms }: { text: string; terms: string[] }) {
  if (!terms.length) return <>{text}</>;
  const escaped = terms
    .filter((t) => t.length >= 3)
    .slice(0, 8)
    .map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  if (!escaped.length) return <>{text}</>;

  const re = new RegExp(`(${escaped.join("|")})`, "gi");
  const segments = text.split(re);
  return (
    <>
      {segments.map((seg, idx) =>
        idx % 2 === 1 ? (
          <mark
            key={idx}
            className="rounded bg-emerald-500/20 px-0.5 text-emerald-700 dark:text-emerald-300"
          >
            {seg}
          </mark>
        ) : (
          <span key={idx}>{seg}</span>
        )
      )}
    </>
  );
}

export function RichText({
  text,
  highlightTerms = [],
}: {
  text: string;
  highlightTerms?: string[];
}) {
  const parts = text.split(/(`[^`]+`)/g);
  return (
    <>
      {parts.map((part, i) =>
        part.startsWith("`") && part.endsWith("`") && part.length > 2 ? (
          <code
            key={i}
            className="mx-0.5 rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0.5 font-mono text-[12px] text-emerald-700 dark:text-emerald-400"
          >
            {part.slice(1, -1)}
          </code>
        ) : (
          <HighlightText key={i} text={part} terms={highlightTerms} />
        )
      )}
    </>
  );
}
