"""Unit tests for IR evaluation metrics."""

import pytest

from rag.eval.metrics import (
    hit_rate_at_k,
    ndcg_at_k,
    percentile,
    precision_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
)


def test_recall_and_hit_rate() -> None:
    ranked = ["c1", "c2", "c3", "c4", "c5"]
    rel = {"c2", "c5"}
    assert recall_at_k(ranked, rel, 1) == 0.0
    assert recall_at_k(ranked, rel, 2) == 0.5
    assert recall_at_k(ranked, rel, 5) == 1.0
    assert hit_rate_at_k(ranked, rel, 1) == 0.0
    assert hit_rate_at_k(ranked, rel, 2) == 1.0


def test_mrr_and_precision() -> None:
    ranked = ["a", "b", "c", "d"]
    assert reciprocal_rank_at_k(ranked, {"c"}, k=10) == pytest.approx(1.0 / 3.0)
    assert reciprocal_rank_at_k(ranked, {"z"}, k=10) == 0.0
    assert precision_at_k(ranked, {"a", "c"}, k=4) == pytest.approx(0.5)


def test_ndcg_at_k_rewards_higher_grade_first() -> None:
    grades = {"best": 2, "ok": 1}
    ideal_order = ["best", "ok", "noise"]
    swapped_order = ["ok", "best", "noise"]
    assert ndcg_at_k(ideal_order, grades, k=3) == pytest.approx(1.0)
    assert ndcg_at_k(swapped_order, grades, k=3) < 1.0


def test_percentile_interpolation() -> None:
    assert percentile([10.0, 20.0, 30.0, 40.0], 50) == pytest.approx(25.0)
    assert percentile([10.0], 95) == pytest.approx(10.0)
    assert percentile([], 50) == 0.0
