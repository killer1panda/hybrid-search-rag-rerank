"""Information retrieval evaluation metrics (Recall@K, MRR, NDCG, MAP, Bootstrap CI)."""

from __future__ import annotations

import math
import random
from statistics import mean


def recall_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Fraction of relevant items retrieved in the top K results."""
    if not relevant_ids or k <= 0:
        return 0.0
    hits = len(set(ranked_ids[:k]) & relevant_ids)
    return hits / len(relevant_ids)


def hit_rate_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """1.0 if at least one relevant item appears in top K, else 0.0."""
    if not relevant_ids or k <= 0:
        return 0.0
    return 1.0 if any(cid in relevant_ids for cid in ranked_ids[:k]) else 0.0


def precision_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Fraction of top K results that are relevant."""
    if k <= 0:
        return 0.0
    top = ranked_ids[:k]
    if not top:
        return 0.0
    hits = sum(1 for cid in top if cid in relevant_ids)
    return hits / len(top)


def average_precision_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int = 10) -> float:
    """Average Precision@K across all relevant documents found within top K."""
    if not relevant_ids or k <= 0:
        return 0.0
    hits = 0
    prec_sum = 0.0
    for rank, cid in enumerate(ranked_ids[:k], start=1):
        if cid in relevant_ids:
            hits += 1
            prec_sum += hits / rank
    return prec_sum / len(relevant_ids)


def reciprocal_rank_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int = 10) -> float:
    """Reciprocal rank of the first relevant item within top K, or 0.0."""
    for rank, cid in enumerate(ranked_ids[:k], start=1):
        if cid in relevant_ids:
            return 1.0 / rank
    return 0.0


def first_relevant_rank(ranked_ids: list[str], relevant_ids: set[str], k: int = 25) -> int | None:
    """1-based rank of the first relevant item within top K, or None."""
    for rank, cid in enumerate(ranked_ids[:k], start=1):
        if cid in relevant_ids:
            return rank
    return None


def ndcg_at_k(
    ranked_ids: list[str],
    relevance_grades: dict[str, int | float],
    k: int = 10,
) -> float:
    """Normalized Discounted Cumulative Gain at K using exponential gain."""
    if not relevance_grades or k <= 0:
        return 0.0

    dcg = 0.0
    for rank, cid in enumerate(ranked_ids[:k], start=1):
        rel = float(relevance_grades.get(cid, 0.0))
        if rel > 0:
            dcg += (2.0**rel - 1.0) / math.log2(rank + 1)

    ideal_rels = sorted((float(r) for r in relevance_grades.values() if r > 0), reverse=True)[:k]
    idcg = sum(
        (2.0**rel - 1.0) / math.log2(rank + 1) for rank, rel in enumerate(ideal_rels, start=1)
    )
    if idcg <= 0.0:
        return 0.0
    return dcg / idcg


def percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile (0-100) for a non-empty list."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def bootstrap_ci(
    values: list[float],
    n_resamples: int = 400,
    seed: int = 42,
) -> tuple[float, float]:
    """Return 95% bootstrap confidence interval (low, high) for the sample mean."""
    if not values:
        return 0.0, 0.0
    if len(values) == 1:
        v = round(values[0], 4)
        return v, v
    rng = random.Random(seed)
    n = len(values)
    means = sorted(mean(values[rng.randrange(n)] for _ in range(n)) for _ in range(n_resamples))
    lo = percentile(means, 2.5)
    hi = percentile(means, 97.5)
    return round(lo, 4), round(hi, 4)


def win_tie_loss(
    baseline_ranks: list[int | None],
    candidate_ranks: list[int | None],
    cutoff: int = 11,
) -> dict[str, int]:
    """Count wins, ties, and losses comparing candidate rank vs. baseline rank."""
    wins = 0
    ties = 0
    losses = 0
    for b_rank, c_rank in zip(baseline_ranks, candidate_ranks):
        b_eff = b_rank if b_rank is not None else cutoff
        c_eff = c_rank if c_rank is not None else cutoff
        if c_eff < b_eff:
            wins += 1
        elif c_eff > b_eff:
            losses += 1
        else:
            ties += 1
    return {"wins": wins, "ties": ties, "losses": losses}


def aggregate_query_metrics(per_query: list[dict[str, float]]) -> dict[str, float]:
    """Macro-average metric dicts across all evaluated queries."""
    if not per_query:
        return {}
    keys = per_query[0].keys()
    return {k: round(mean(row[k] for row in per_query), 4) for k in keys}
