"""Unit tests for classifier and IR evaluation metrics."""

from __future__ import annotations

import numpy as np
import pytest

from catalogsearch.evaluation.classifier_metrics import (
    compute_classifier_metrics,
    evaluate_confidence_thresholds,
)
from catalogsearch.evaluation.ir_metrics import (
    average_precision,
    evaluate_ir_rankings,
    mean_average_precision,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_classifier_metrics_and_thresholds():
    y_true = ["search", "search", "info", "info"]
    y_pred = ["search", "info", "info", "info"]
    y_proba = np.array([[0.1, 0.9], [0.6, 0.4], [0.95, 0.05], [0.85, 0.15]])

    metrics = compute_classifier_metrics(y_true, y_pred, y_proba=y_proba, classes=["info", "search"])
    assert metrics["accuracy"] == 0.75
    assert metrics["confusion_matrix"] == [[1, 1], [0, 2]]
    assert metrics["roc_auc"] is not None

    confs = [0.90, 0.60, 0.95, 0.85]
    sweep = evaluate_confidence_thresholds(y_true, y_pred, confs, thresholds=(0.50, 0.70, 0.90))
    # At threshold 0.70, the single misclassified 0.60 query is filtered out -> 100% selective accuracy
    row_70 = sweep[sweep["threshold"] == 0.70].iloc[0]
    assert row_70["coverage"] == 0.75
    assert row_70["selective_accuracy"] == 1.0


def test_ir_metrics_exact_values():
    retrieved = ["d1", "d2", "d3", "d4"]
    relevant = {"d1", "d3"}

    assert precision_at_k(retrieved, relevant, k=2) == pytest.approx(0.5)
    assert recall_at_k(retrieved, relevant, k=2) == pytest.approx(0.5)
    assert recall_at_k(retrieved, relevant, k=4) == pytest.approx(1.0)
    # AP = (1/1 + 2/3) / 2 = 5/6
    assert average_precision(retrieved, relevant) == pytest.approx(5.0 / 6.0)
    assert reciprocal_rank(["d2", "d3", "d1"], relevant) == pytest.approx(0.5)

    qrels_single = {"d1": 3, "d2": 0, "d3": 2, "d4": 1}
    # Ideal ordering is d1(3), d3(2), d4(1), d2(0) -> perfect nDCG = 1.0
    assert ndcg_at_k(["d1", "d3", "d4", "d2"], qrels_single, k=4) == pytest.approx(1.0)
    assert 0.0 < ndcg_at_k(["d2", "d1", "d3", "d4"], qrels_single, k=4) < 1.0


def test_aggregate_ir_evaluation():
    rankings = {"q1": ["a", "b", "c"], "q2": ["x", "y"]}
    qrels = {"q1": {"a": 3, "c": 2, "b": 0}, "q2": {"y": 3, "x": 0}}
    scores = evaluate_ir_rankings(rankings, qrels, ks=(2, 3))
    assert scores["MRR"] == pytest.approx(0.75)
    assert scores["MAP"] == pytest.approx(
        mean_average_precision(rankings, {"q1": {"a", "c"}, "q2": {"y"}}), abs=1e-4
    )
    assert scores["MRR"] == pytest.approx(
        mean_reciprocal_rank(rankings, {"q1": {"a", "c"}, "q2": {"y"}}), abs=1e-4
    )
    assert "nDCG@3" in scores
