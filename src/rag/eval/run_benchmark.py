"""Reproducible Recall@K, MRR, and NDCG benchmark runner and report publisher."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rag.config import Settings, get_settings
from rag.eval.metrics import (
    aggregate_query_metrics,
    first_relevant_rank,
    hit_rate_at_k,
    ndcg_at_k,
    percentile,
    recall_at_k,
    reciprocal_rank_at_k,
)
from rag.models import FusionMethod, RetrievalMode, SearchRequest
from rag.pipeline import HybridRAGPipeline

BENCHMARK_MODES: list[tuple[str, RetrievalMode]] = [
    ("bm25", RetrievalMode.BM25),
    ("dense", RetrievalMode.DENSE),
    ("hybrid_rrf", RetrievalMode.HYBRID),
    ("hybrid_rerank", RetrievalMode.HYBRID_RERANK),
]


def load_golden_queries(path: Path) -> list[dict[str, Any]]:
    """Load golden evaluation dataset JSON."""
    return json.loads(path.read_text(encoding="utf-8"))


def _evaluate_mode(
    pipeline: HybridRAGPipeline,
    queries: list[dict[str, Any]],
    mode: RetrievalMode,
    candidate_k: int,
    eval_top_k: int = 10,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    per_query_metrics: list[dict[str, float]] = []
    per_query_details: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    by_category: dict[str, list[dict[str, float]]] = {}

    for item in queries:
        qid = item["query_id"]
        category = item.get("category", "general")
        query_text = item["query"]
        grades: dict[str, int] = item["relevant_chunks"]
        relevant_ids = set(grades.keys())

        resp = pipeline.search(
            SearchRequest(
                query=query_text,
                mode=mode,
                fusion=FusionMethod.RRF,
                top_k=eval_top_k,
                candidate_k=candidate_k,
                dense_weight=pipeline.settings.dense_weight,
                bm25_weight=pipeline.settings.bm25_weight,
                rrf_k=pipeline.settings.rrf_k,
            )
        )

        ranked_ids = [r.chunk_id for r in resp.results]
        metrics = {
            "recall@1": recall_at_k(ranked_ids, relevant_ids, 1),
            "recall@3": recall_at_k(ranked_ids, relevant_ids, 3),
            "recall@5": recall_at_k(ranked_ids, relevant_ids, 5),
            "recall@10": recall_at_k(ranked_ids, relevant_ids, 10),
            "hit_rate@1": hit_rate_at_k(ranked_ids, relevant_ids, 1),
            "hit_rate@5": hit_rate_at_k(ranked_ids, relevant_ids, 5),
            "mrr@10": reciprocal_rank_at_k(ranked_ids, relevant_ids, 10),
            "ndcg@10": ndcg_at_k(ranked_ids, grades, 10),
        }
        per_query_metrics.append(metrics)
        by_category.setdefault(category, []).append(metrics)
        latencies_ms.append(resp.timings.total_ms)

        per_query_details.append(
            {
                "query_id": qid,
                "category": category,
                "query": query_text,
                "relevant_chunks": list(relevant_ids),
                "top5_chunks": ranked_ids[:5],
                "first_relevant_rank": first_relevant_rank(ranked_ids, relevant_ids, eval_top_k),
                "metrics": {k: round(v, 4) for k, v in metrics.items()},
                "latency_ms": resp.timings.total_ms,
            }
        )

    summary = aggregate_query_metrics(per_query_metrics)
    summary["p50_latency_ms"] = round(percentile(latencies_ms, 50), 2)
    summary["p95_latency_ms"] = round(percentile(latencies_ms, 95), 2)
    summary["category_breakdown"] = {
        cat: aggregate_query_metrics(rows) for cat, rows in sorted(by_category.items())
    }
    return summary, per_query_details


def _generate_svg_chart(summary_by_mode: dict[str, dict[str, Any]], out_path: Path) -> None:
    """Render a clean, self-contained SVG grouped bar chart of Recall@1/3/5 and MRR@10."""
    modes = [
        ("bm25", "BM25", "#64748b"),
        ("dense", "Dense", "#38bdf8"),
        ("hybrid_rrf", "Hybrid (RRF)", "#818cf8"),
        ("hybrid_rerank", "Hybrid + Rerank", "#10b981"),
    ]
    metric_keys = [
        ("recall@1", "Recall@1"),
        ("recall@3", "Recall@3"),
        ("recall@5", "Recall@5"),
        ("mrr@10", "MRR@10"),
        ("ndcg@10", "NDCG@10"),
    ]

    width, height = 820, 360
    pad_left, pad_top, pad_bottom, pad_right = 64, 58, 56, 24
    chart_w = width - pad_left - pad_right
    chart_h = height - pad_top - pad_bottom

    group_w = chart_w / len(metric_keys)
    bar_w = 24
    gap = 6

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" rx="12" fill="#0f172a"/>',
        (
            '<text x="64" y="30" fill="#f8fafc" font-family="Inter, system-ui, sans-serif" '
            'font-size="16" font-weight="700">'
            "Retrieval Benchmark: Before vs. After Cross-Encoder Reranking</text>"
        ),
    ]

    # Legend
    lx = 64
    for _, label, color in modes:
        lines.append(f'<rect x="{lx}" y="42" width="12" height="12" rx="2" fill="{color}"/>')
        lines.append(
            f'<text x="{lx + 18}" y="52" fill="#cbd5e1" font-family="Inter, system-ui, sans-serif" font-size="11">{label}</text>'
        )
        lx += 130

    # Grid lines
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = pad_top + chart_h * (1.0 - tick)
        lines.append(f'<line x1="{pad_left}" y1="{y:.1f}" x2="{width - pad_right}" y2="{y:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(
            f'<text x="{pad_left - 10}" y="{y + 4:.1f}" text-anchor="end" fill="#94a3b8" font-family="Inter, system-ui, sans-serif" font-size="11">{tick:.2f}</text>'
        )

    # Bars
    for g_idx, (m_key, m_label) in enumerate(metric_keys):
        gx = pad_left + g_idx * group_w + (group_w - (4 * bar_w + 3 * gap)) / 2
        for b_idx, (mode_key, _, color) in enumerate(modes):
            val = float(summary_by_mode[mode_key][m_key])
            bh = max(2.0, chart_h * val)
            bx = gx + b_idx * (bar_w + gap)
            by = pad_top + chart_h - bh
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" rx="4" fill="{color}"/>')
            lines.append(
                f'<text x="{bx + bar_w / 2:.1f}" y="{by - 5:.1f}" text-anchor="middle" fill="#e2e8f0" font-family="Inter, system-ui, sans-serif" font-size="9.5">{val:.2f}</text>'
            )
        label_x = pad_left + g_idx * group_w + group_w / 2
        lines.append(
            f'<text x="{label_x:.1f}" y="{height - 20}" text-anchor="middle" fill="#e2e8f0" font-family="Inter, system-ui, sans-serif" font-size="12" font-weight="600">{m_label}</text>'
        )

    lines.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _build_markdown_report(report: dict[str, Any]) -> str:
    modes = report["modes"]
    before = modes["hybrid_rrf"]
    after = modes["hybrid_rerank"]
    deltas = report["reranker_delta_vs_hybrid"]
    meta = report["metadata"]

    def pct_gain(delta: float, base: float) -> str:
        rel = (delta / base * 100.0) if base > 0 else 0.0
        sign = "+" if delta >= 0 else ""
        return f"{sign}{delta:.4f} ({sign}{rel:.1f}%)"

    lines = [
        "# Hybrid Search RAG with Cross-Encoder Reranking — Benchmark Report",
        "",
        f"- **Generated (UTC)**: `{meta['timestamp_utc']}`",
        f"- **Corpus**: `{meta['num_documents']}` documents / `{meta['num_chunks']}` chunks",
        f"- **Evaluation Set**: `{meta['num_queries']}` curated queries (`lexical`, `semantic`, `precision_distractor`)",
        f"- **Embedding Model**: `{meta['embedding_model']}`",
        f"- **Cross-Encoder Reranker**: `{meta['cross_encoder_model']}`",
        f"- **Vector Backend**: `{meta['vector_backend']}` | **RRF `k`**: `{meta['rrf_k']}` | **Candidate Pool**: `top_{meta['candidate_k']}`",
        "",
        "![Retrieval Benchmark Chart](./benchmark_chart.svg)",
        "",
        "## Headline Results (Before vs. After Reranking)",
        "",
        "| Retrieval Pipeline | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 | NDCG@10 | p50 Latency | p95 Latency |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    display_names = {
        "bm25": "BM25 (Sparse Only)",
        "dense": "Dense Bi-Encoder Only",
        "hybrid_rrf": "Hybrid RRF (**Before Rerank**)",
        "hybrid_rerank": "Hybrid RRF + Cross-Encoder (**After Rerank**)",
    }
    for key in ("bm25", "dense", "hybrid_rrf", "hybrid_rerank"):
        m = modes[key]
        lines.append(
            f"| {display_names[key]} | {m['recall@1']:.4f} | {m['recall@3']:.4f} | "
            f"{m['recall@5']:.4f} | {m['recall@10']:.4f} | {m['mrr@10']:.4f} | "
            f"{m['ndcg@10']:.4f} | {m['p50_latency_ms']:.1f} ms | {m['p95_latency_ms']:.1f} ms |"
        )

    lines.extend(
        [
            "",
            "### Net Reranker Gains (`hybrid_rerank` vs. `hybrid_rrf`)",
            "",
            f"- **Recall@1**: `{pct_gain(deltas['recall@1'], before['recall@1'])}`",
            f"- **Recall@3**: `{pct_gain(deltas['recall@3'], before['recall@3'])}`",
            f"- **Recall@5**: `{pct_gain(deltas['recall@5'], before['recall@5'])}`",
            f"- **MRR@10**: `{pct_gain(deltas['mrr@10'], before['mrr@10'])}`",
            f"- **NDCG@10**: `{pct_gain(deltas['ndcg@10'], before['ndcg@10'])}`",
            f"- **Latency Overhead (p50)**: `+{after['p50_latency_ms'] - before['p50_latency_ms']:.1f} ms`",
            "",
            "## Breakdown by Query Category",
            "",
            "| Category | Pipeline | Recall@1 | Recall@3 | MRR@10 | NDCG@10 |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )

    categories = sorted(before["category_breakdown"].keys())
    for cat in categories:
        for key, label in (
            ("bm25", "BM25"),
            ("dense", "Dense"),
            ("hybrid_rrf", "Hybrid (Before)"),
            ("hybrid_rerank", "Hybrid + Rerank (After)"),
        ):
            cm = modes[key]["category_breakdown"].get(cat, {})
            if cm:
                lines.append(
                    f"| `{cat}` | {label} | {cm['recall@1']:.4f} | {cm['recall@3']:.4f} | "
                    f"{cm['mrr@10']:.4f} | {cm['ndcg@10']:.4f} |"
                )

    lines.extend(
        [
            "",
            "## Notable Query Rank Transitions (Before → After Reranking)",
            "",
            "| Query ID | Category | Query | Hybrid Rank | Reranked Rank | Δ Rank |",
            "|---|---|---|---:|---:|---:|",
        ]
    )

    for t in report["rank_transitions"][:12]:
        b_rank = t["before_rank"] if t["before_rank"] is not None else ">10"
        a_rank = t["after_rank"] if t["after_rank"] is not None else ">10"
        delta_str = f"+{t['rank_improvement']}" if t["rank_improvement"] > 0 else str(t["rank_improvement"])
        lines.append(
            f"| `{t['query_id']}` | `{t['category']}` | {t['query']} | {b_rank} | {a_rank} | {delta_str} |"
        )

    lines.append("")
    return "\n".join(lines)


def run_benchmark(
    corpus_dir: Path = Path("data/corpus"),
    eval_path: Path = Path("data/eval/golden_queries.json"),
    results_out: Path | None = None,
    report_out: Path | None = None,
    settings: Settings | None = None,
    candidate_k: int = 25,
) -> dict[str, Any]:
    """Ingest corpus into an isolated benchmark index, run all 4 modes, and publish reports."""
    cfg = settings or get_settings()
    results_path = results_out or cfg.benchmark_results_path
    report_path = report_out or cfg.benchmark_report_path

    pipeline = HybridRAGPipeline(settings=cfg)
    ingest_stats = pipeline.ingest_directory(corpus_dir, clear_first=True)
    queries = load_golden_queries(eval_path)

    mode_summaries: dict[str, dict[str, Any]] = {}
    mode_details: dict[str, list[dict[str, Any]]] = {}

    # Warm up models once before timed runs so cold-start download/load doesn't skew p95
    if queries:
        pipeline.search(
            SearchRequest(
                query=queries[0]["query"],
                mode=RetrievalMode.HYBRID_RERANK,
                top_k=5,
                candidate_k=candidate_k,
            )
        )

    for mode_key, mode_enum in BENCHMARK_MODES:
        summary, details = _evaluate_mode(
            pipeline=pipeline,
            queries=queries,
            mode=mode_enum,
            candidate_k=candidate_k,
            eval_top_k=10,
        )
        mode_summaries[mode_key] = summary
        mode_details[mode_key] = details

    before = mode_summaries["hybrid_rrf"]
    after = mode_summaries["hybrid_rerank"]
    deltas = {
        metric: round(after[metric] - before[metric], 4)
        for metric in ("recall@1", "recall@3", "recall@5", "recall@10", "mrr@10", "ndcg@10")
    }

    transitions: list[dict[str, Any]] = []
    for b_row, a_row in zip(mode_details["hybrid_rrf"], mode_details["hybrid_rerank"]):
        b_rank = b_row["first_relevant_rank"]
        a_rank = a_row["first_relevant_rank"]
        b_eff = b_rank if b_rank is not None else 11
        a_eff = a_rank if a_rank is not None else 11
        improvement = b_eff - a_eff
        if improvement != 0:
            transitions.append(
                {
                    "query_id": b_row["query_id"],
                    "category": b_row["category"],
                    "query": b_row["query"],
                    "before_rank": b_rank,
                    "after_rank": a_rank,
                    "rank_improvement": improvement,
                }
            )
    transitions.sort(key=lambda item: item["rank_improvement"], reverse=True)

    report: dict[str, Any] = {
        "metadata": {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "num_documents": ingest_stats.documents_processed,
            "num_chunks": ingest_stats.chunks_indexed,
            "num_queries": len(queries),
            "embedding_model": cfg.embedding_model,
            "cross_encoder_model": cfg.cross_encoder_model,
            "vector_backend": cfg.vector_backend,
            "rrf_k": cfg.rrf_k,
            "dense_weight": cfg.dense_weight,
            "bm25_weight": cfg.bm25_weight,
            "candidate_k": candidate_k,
        },
        "modes": mode_summaries,
        "reranker_delta_vs_hybrid": deltas,
        "rank_transitions": transitions,
        "per_query": mode_details,
    }

    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    chart_path = report_path.parent / "benchmark_chart.svg"
    _generate_svg_chart(mode_summaries, chart_path)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(_build_markdown_report(report), encoding="utf-8")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Hybrid Search RAG vs Reranker benchmarks.")
    parser.add_argument("--corpus-dir", type=Path, default=Path("data/corpus"))
    parser.add_argument("--eval-path", type=Path, default=Path("data/eval/golden_queries.json"))
    parser.add_argument("--candidate-k", type=int, default=25)
    args = parser.parse_args()

    report = run_benchmark(
        corpus_dir=args.corpus_dir,
        eval_path=args.eval_path,
        candidate_k=args.candidate_k,
    )
    print(json.dumps({"modes": report["modes"], "deltas": report["reranker_delta_vs_hybrid"]}, indent=2))


if __name__ == "__main__":
    main()
