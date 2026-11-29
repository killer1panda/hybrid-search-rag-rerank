"""Reproducible Recall@K, MRR, MAP, and NDCG benchmark runner with regression gates."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import Any

from rag.config import Settings, get_settings
from rag.eval.metrics import (
    aggregate_query_metrics,
    average_precision_at_k,
    bootstrap_ci,
    first_relevant_rank,
    hit_rate_at_k,
    ndcg_at_k,
    percentile,
    precision_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
    win_tie_loss,
)
from rag.models import FusionMethod, RetrievalMode, SearchRequest
from rag.pipeline import HybridRAGPipeline

BENCHMARK_MODES: list[tuple[str, RetrievalMode, FusionMethod]] = [
    ("bm25", RetrievalMode.BM25, FusionMethod.RRF),
    ("dense", RetrievalMode.DENSE, FusionMethod.RRF),
    ("hybrid_rrf", RetrievalMode.HYBRID, FusionMethod.RRF),
    ("hybrid_weighted", RetrievalMode.HYBRID, FusionMethod.WEIGHTED),
    ("hybrid_rerank", RetrievalMode.HYBRID_RERANK, FusionMethod.RRF),
]


def load_golden_queries(path: Path) -> list[dict[str, Any]]:
    """Load golden evaluation dataset JSON."""
    return json.loads(path.read_text(encoding="utf-8"))


def validate_golden_queries(
    queries: list[dict[str, Any]],
    indexed_chunk_ids: set[str],
) -> None:
    """Verify every ground-truth chunk ID in golden_queries exists in the indexed corpus."""
    missing: list[str] = []
    for item in queries:
        for cid in item.get("relevant_chunks", {}):
            if cid not in indexed_chunk_ids:
                missing.append(f"{item['query_id']}:{cid}")
    if missing:
        raise ValueError(
            "Golden evaluation dataset references missing chunk IDs: " + ", ".join(missing)
        )


def _evaluate_mode(
    pipeline: HybridRAGPipeline,
    queries: list[dict[str, Any]],
    mode: RetrievalMode,
    fusion: FusionMethod,
    candidate_k: int,
    eval_top_k: int = 10,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    per_query_metrics: list[dict[str, float]] = []
    per_query_details: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    by_category: dict[str, list[dict[str, float]]] = {}
    missed_at_5: list[dict[str, Any]] = []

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
                fusion=fusion,
                top_k=eval_top_k,
                candidate_k=candidate_k,
                dense_weight=pipeline.settings.dense_weight,
                bm25_weight=pipeline.settings.bm25_weight,
                rrf_k=pipeline.settings.rrf_k,
                deduplicate=False,
            )
        )

        ranked_ids = [r.chunk_id for r in resp.results]
        metrics = {
            "recall@1": recall_at_k(ranked_ids, relevant_ids, 1),
            "recall@3": recall_at_k(ranked_ids, relevant_ids, 3),
            "recall@5": recall_at_k(ranked_ids, relevant_ids, 5),
            "recall@10": recall_at_k(ranked_ids, relevant_ids, 10),
            "precision@1": precision_at_k(ranked_ids, relevant_ids, 1),
            "precision@3": precision_at_k(ranked_ids, relevant_ids, 3),
            "precision@5": precision_at_k(ranked_ids, relevant_ids, 5),
            "hit_rate@1": hit_rate_at_k(ranked_ids, relevant_ids, 1),
            "hit_rate@3": hit_rate_at_k(ranked_ids, relevant_ids, 3),
            "hit_rate@5": hit_rate_at_k(ranked_ids, relevant_ids, 5),
            "hit_rate@10": hit_rate_at_k(ranked_ids, relevant_ids, 10),
            "mrr@10": reciprocal_rank_at_k(ranked_ids, relevant_ids, 10),
            "map@10": average_precision_at_k(ranked_ids, relevant_ids, 10),
            "ndcg@10": ndcg_at_k(ranked_ids, grades, 10),
        }
        per_query_metrics.append(metrics)
        by_category.setdefault(category, []).append(metrics)
        latencies_ms.append(resp.timings.total_ms)

        first_rank = first_relevant_rank(ranked_ids, relevant_ids, eval_top_k)
        if metrics["hit_rate@5"] == 0.0:
            missed_at_5.append(
                {
                    "query_id": qid,
                    "category": category,
                    "query": query_text,
                    "expected": list(relevant_ids),
                    "got_top5": ranked_ids[:5],
                }
            )

        per_query_details.append(
            {
                "query_id": qid,
                "category": category,
                "query": query_text,
                "relevant_chunks": list(relevant_ids),
                "top5_chunks": ranked_ids[:5],
                "first_relevant_rank": first_rank,
                "metrics": {k: round(v, 4) for k, v in metrics.items()},
                "latency_ms": resp.timings.total_ms,
            }
        )

    summary = aggregate_query_metrics(per_query_metrics)
    summary["mean_latency_ms"] = round(mean(latencies_ms), 2) if latencies_ms else 0.0
    summary["p50_latency_ms"] = round(percentile(latencies_ms, 50), 2)
    summary["p95_latency_ms"] = round(percentile(latencies_ms, 95), 2)
    summary["p99_latency_ms"] = round(percentile(latencies_ms, 99), 2)
    summary["bootstrap_ci_95"] = {
        "recall@1": list(bootstrap_ci([m["recall@1"] for m in per_query_metrics])),
        "mrr@10": list(bootstrap_ci([m["mrr@10"] for m in per_query_metrics])),
    }
    summary["missed_at_5"] = missed_at_5
    summary["category_breakdown"] = {
        cat: {**aggregate_query_metrics(rows), "num_queries": len(rows)}
        for cat, rows in sorted(by_category.items())
    }
    return summary, per_query_details


def _generate_svg_chart(summary_by_mode: dict[str, dict[str, Any]], out_path: Path) -> None:
    """Render a self-contained SVG grouped bar chart across all 5 evaluated pipelines."""
    modes = [
        ("bm25", "BM25", "#71717a"),
        ("dense", "Dense", "#38bdf8"),
        ("hybrid_rrf", "Hybrid RRF", "#f59e0b"),
        ("hybrid_weighted", "Hybrid Wtd", "#a78bfa"),
        ("hybrid_rerank", "Hybrid + Rerank", "#10b981"),
    ]
    metric_keys = [
        ("recall@1", "Recall@1"),
        ("recall@3", "Recall@3"),
        ("recall@5", "Recall@5"),
        ("mrr@10", "MRR@10"),
        ("ndcg@10", "NDCG@10"),
    ]

    width, height = 880, 370
    pad_left, pad_top, pad_bottom, pad_right = 64, 62, 56, 24
    chart_w = width - pad_left - pad_right
    chart_h = height - pad_top - pad_bottom

    group_w = chart_w / len(metric_keys)
    bar_w = 20
    gap = 5

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" rx="12" fill="#09090b"/>',
        (
            '<text x="64" y="30" fill="#fafafa" font-family="Inter, system-ui, sans-serif" '
            'font-size="16" font-weight="700">'
            "Retrieval Benchmark: Sparse vs. Dense vs. Hybrid vs. Cross-Encoder Reranking</text>"
        ),
    ]

    lx = 64
    for _, label, color in modes:
        lines.append(f'<rect x="{lx}" y="42" width="11" height="11" rx="2" fill="{color}"/>')
        lines.append(
            f'<text x="{lx + 16}" y="52" fill="#d4d4d8" font-family="Inter, system-ui, sans-serif" font-size="11">{label}</text>'
        )
        lx += 132

    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = pad_top + chart_h * (1.0 - tick)
        lines.append(
            f'<line x1="{pad_left}" y1="{y:.1f}" x2="{width - pad_right}" y2="{y:.1f}" stroke="#27272a" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{pad_left - 10}" y="{y + 4:.1f}" text-anchor="end" fill="#a1a1aa" font-family="Inter, system-ui, sans-serif" font-size="11">{tick:.2f}</text>'
        )

    for g_idx, (m_key, m_label) in enumerate(metric_keys):
        gx = pad_left + g_idx * group_w + (group_w - (len(modes) * bar_w + (len(modes) - 1) * gap)) / 2
        for b_idx, (mode_key, _, color) in enumerate(modes):
            val = float(summary_by_mode[mode_key][m_key])
            bh = max(2.0, chart_h * val)
            bx = gx + b_idx * (bar_w + gap)
            by = pad_top + chart_h - bh
            lines.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" rx="3" fill="{color}"/>'
            )
            lines.append(
                f'<text x="{bx + bar_w / 2:.1f}" y="{by - 5:.1f}" text-anchor="middle" fill="#e4e4e7" font-family="Inter, system-ui, sans-serif" font-size="9">{val:.2f}</text>'
            )
        label_x = pad_left + g_idx * group_w + group_w / 2
        lines.append(
            f'<text x="{label_x:.1f}" y="{height - 20}" text-anchor="middle" fill="#fafafa" font-family="Inter, system-ui, sans-serif" font-size="12" font-weight="600">{m_label}</text>'
        )

    lines.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _build_markdown_report(report: dict[str, Any]) -> str:
    modes = report["modes"]
    before = modes["hybrid_rrf"]
    after = modes["hybrid_rerank"]
    deltas = report["reranker_delta_vs_hybrid"]
    wtl = report["win_tie_loss_vs_hybrid"]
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
        "| Retrieval Pipeline | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 | MAP@10 | NDCG@10 | p50 | p95 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    display_names = {
        "bm25": "BM25 (Sparse Only)",
        "dense": "Dense Bi-Encoder Only",
        "hybrid_rrf": "Hybrid RRF (**Before Rerank**)",
        "hybrid_weighted": "Hybrid Weighted Linear",
        "hybrid_rerank": "Hybrid RRF + Cross-Encoder (**After Rerank**)",
    }
    for key in ("bm25", "dense", "hybrid_rrf", "hybrid_weighted", "hybrid_rerank"):
        m = modes[key]
        lines.append(
            f"| {display_names[key]} | {m['recall@1']:.4f} | {m['recall@3']:.4f} | "
            f"{m['recall@5']:.4f} | {m['recall@10']:.4f} | {m['mrr@10']:.4f} | "
            f"{m['map@10']:.4f} | {m['ndcg@10']:.4f} | {m['p50_latency_ms']:.1f} ms | {m['p95_latency_ms']:.1f} ms |"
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
            f"- **MAP@10**: `{pct_gain(deltas['map@10'], before['map@10'])}`",
            f"- **NDCG@10**: `{pct_gain(deltas['ndcg@10'], before['ndcg@10'])}`",
            f"- **Query Win / Tie / Loss**: `{wtl['wins']} wins / {wtl['ties']} ties / {wtl['losses']} losses`",
            f"- **Latency Overhead (p50)**: `+{after['p50_latency_ms'] - before['p50_latency_ms']:.1f} ms`",
            "",
            "## Breakdown by Query Category",
            "",
            "| Category | Queries | Pipeline | Recall@1 | Recall@3 | MRR@10 | NDCG@10 |",
            "|---|---:|---|---:|---:|---:|---:|",
        ]
    )

    categories = sorted(before["category_breakdown"].keys())
    for cat in categories:
        for key, label in (
            ("bm25", "BM25"),
            ("dense", "Dense"),
            ("hybrid_rrf", "Hybrid RRF (Before)"),
            ("hybrid_weighted", "Hybrid Weighted"),
            ("hybrid_rerank", "Hybrid + Rerank (After)"),
        ):
            cm = modes[key]["category_breakdown"].get(cat, {})
            if cm:
                lines.append(
                    f"| `{cat}` | {cm['num_queries']} | {label} | {cm['recall@1']:.4f} | "
                    f"{cm['recall@3']:.4f} | {cm['mrr@10']:.4f} | {cm['ndcg@10']:.4f} |"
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

    for t in report["rank_transitions"][:15]:
        b_rank = t["before_rank"] if t["before_rank"] is not None else ">10"
        a_rank = t["after_rank"] if t["after_rank"] is not None else ">10"
        delta_str = f"+{t['rank_improvement']}" if t["rank_improvement"] > 0 else str(t["rank_improvement"])
        lines.append(
            f"| `{t['query_id']}` | `{t['category']}` | {t['query']} | {b_rank} | {a_rank} | {delta_str} |"
        )

    lines.append("")
    return "\n".join(lines)


def run_weight_sweep(
    pipeline: HybridRAGPipeline,
    queries: list[dict[str, Any]],
    candidate_k: int = 25,
) -> list[dict[str, Any]]:
    """Sweep dense/bm25 fusion weights to inspect Stage-1 RRF sensitivity."""
    sweep_results: list[dict[str, Any]] = []
    original_dense = pipeline.settings.dense_weight
    original_bm25 = pipeline.settings.bm25_weight
    try:
        for dw in (0.2, 0.4, 0.55, 0.7, 0.85):
            bw = round(1.0 - dw, 2)
            pipeline.settings.dense_weight = dw
            pipeline.settings.bm25_weight = bw
            summary, _ = _evaluate_mode(
                pipeline=pipeline,
                queries=queries,
                mode=RetrievalMode.HYBRID,
                fusion=FusionMethod.RRF,
                candidate_k=candidate_k,
                eval_top_k=10,
            )
            sweep_results.append(
                {
                    "dense_weight": dw,
                    "bm25_weight": bw,
                    "recall@1": summary["recall@1"],
                    "recall@5": summary["recall@5"],
                    "mrr@10": summary["mrr@10"],
                    "ndcg@10": summary["ndcg@10"],
                }
            )
    finally:
        pipeline.settings.dense_weight = original_dense
        pipeline.settings.bm25_weight = original_bm25
    return sweep_results


def run_benchmark(
    corpus_dir: Path = Path("data/corpus"),
    eval_path: Path = Path("data/eval/golden_queries.json"),
    results_out: Path | None = None,
    report_out: Path | None = None,
    settings: Settings | None = None,
    candidate_k: int = 25,
    eval_top_k: int = 10,
    sweep_weights: bool = False,
) -> dict[str, Any]:
    """Ingest corpus, validate ground truth, run all 5 pipelines, and publish reports."""
    cfg = settings or get_settings()
    results_path = results_out or cfg.benchmark_results_path
    report_path = report_out or cfg.benchmark_report_path

    pipeline = HybridRAGPipeline(settings=cfg)
    ingest_stats = pipeline.ingest_directory(corpus_dir, clear_first=True)
    queries = load_golden_queries(eval_path)

    indexed_ids = {c.chunk_id for c in pipeline.bm25_index._chunks}
    validate_golden_queries(queries, indexed_ids)

    mode_summaries: dict[str, dict[str, Any]] = {}
    mode_details: dict[str, list[dict[str, Any]]] = {}

    if queries:
        pipeline.search(
            SearchRequest(
                query=queries[0]["query"],
                mode=RetrievalMode.HYBRID_RERANK,
                top_k=5,
                candidate_k=candidate_k,
            )
        )

    for mode_key, mode_enum, fusion_enum in BENCHMARK_MODES:
        summary, details = _evaluate_mode(
            pipeline=pipeline,
            queries=queries,
            mode=mode_enum,
            fusion=fusion_enum,
            candidate_k=candidate_k,
            eval_top_k=eval_top_k,
        )
        mode_summaries[mode_key] = summary
        mode_details[mode_key] = details

    before = mode_summaries["hybrid_rrf"]
    after = mode_summaries["hybrid_rerank"]
    deltas = {
        metric: round(after[metric] - before[metric], 4)
        for metric in ("recall@1", "recall@3", "recall@5", "recall@10", "mrr@10", "map@10", "ndcg@10")
    }

    before_ranks = [row["first_relevant_rank"] for row in mode_details["hybrid_rrf"]]
    after_ranks = [row["first_relevant_rank"] for row in mode_details["hybrid_rerank"]]
    wtl = win_tie_loss(before_ranks, after_ranks, cutoff=eval_top_k + 1)

    transitions: list[dict[str, Any]] = []
    for b_row, a_row in zip(mode_details["hybrid_rrf"], mode_details["hybrid_rerank"]):
        b_rank = b_row["first_relevant_rank"]
        a_rank = a_row["first_relevant_rank"]
        b_eff = b_rank if b_rank is not None else eval_top_k + 1
        a_eff = a_rank if a_rank is not None else eval_top_k + 1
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
        "win_tie_loss_vs_hybrid": wtl,
        "rank_transitions": transitions,
        "per_query": mode_details,
    }
    if sweep_weights:
        report["weight_sweep"] = run_weight_sweep(pipeline, queries, candidate_k=candidate_k)

    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    chart_path = report_path.parent / "benchmark_chart.svg"
    _generate_svg_chart(mode_summaries, chart_path)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(_build_markdown_report(report), encoding="utf-8")

    return report


def check_regression_gates(
    report: dict[str, Any],
    min_recall5: float | None = None,
    min_mrr10: float | None = None,
) -> list[str]:
    """Return list of failed regression gate descriptions, empty if all pass."""
    failures: list[str] = []
    rerank = report["modes"]["hybrid_rerank"]
    if min_recall5 is not None and rerank["recall@5"] < min_recall5:
        failures.append(f"Recall@5 {rerank['recall@5']:.4f} < threshold {min_recall5:.4f}")
    if min_mrr10 is not None and rerank["mrr@10"] < min_mrr10:
        failures.append(f"MRR@10 {rerank['mrr@10']:.4f} < threshold {min_mrr10:.4f}")
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Hybrid Search RAG vs Reranker benchmarks.")
    parser.add_argument("--corpus-dir", type=Path, default=Path("data/corpus"))
    parser.add_argument("--eval-path", type=Path, default=Path("data/eval/golden_queries.json"))
    parser.add_argument("--candidate-k", type=int, default=25)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--sweep-weights", action="store_true")
    parser.add_argument("--min-recall5", type=float, default=None)
    parser.add_argument("--min-mrr10", type=float, default=None)
    args = parser.parse_args()

    report = run_benchmark(
        corpus_dir=args.corpus_dir,
        eval_path=args.eval_path,
        candidate_k=args.candidate_k,
        eval_top_k=args.top_k,
        sweep_weights=args.sweep_weights,
    )
    print(
        json.dumps(
            {
                "modes": report["modes"],
                "deltas": report["reranker_delta_vs_hybrid"],
                "win_tie_loss": report["win_tie_loss_vs_hybrid"],
            },
            indent=2,
        )
    )
    failures = check_regression_gates(
        report,
        min_recall5=args.min_recall5,
        min_mrr10=args.min_mrr10,
    )
    if failures:
        print("BENCHMARK REGRESSION GATE FAILED:", "; ".join(failures), file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
