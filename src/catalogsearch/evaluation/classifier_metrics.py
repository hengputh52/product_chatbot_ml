"""Classification evaluation metrics, threshold sweeps, and confusion matrix plotting."""

from __future__ import annotations

from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from catalogsearch import config


def compute_classifier_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    y_proba: np.ndarray | None = None,
    classes: Sequence[str] | None = None,
    labels: Sequence[str] = config.INTENT_LABELS,
) -> dict[str, Any]:
    """Compute accuracy, precision, recall, F1, ROC-AUC, and confusion matrix."""
    y_true_arr = np.asarray(list(y_true))
    y_pred_arr = np.asarray(list(y_pred))
    label_list = list(labels)

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=label_list)
    roc_auc: float | None = None
    if y_proba is not None and len(np.unique(y_true_arr)) == 2:
        cls_list = list(classes) if classes is not None else sorted(np.unique(y_true_arr))
        if "info" in cls_list:
            pos_idx = cls_list.index("info")
            y_bin = (y_true_arr == "info").astype(int)
            roc_auc = round(float(roc_auc_score(y_bin, y_proba[:, pos_idx])), 4)

    return {
        "accuracy": round(float(accuracy_score(y_true_arr, y_pred_arr)), 4),
        "precision_macro": round(float(precision_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)), 4),
        "f1_search": round(float(f1_score(y_true_arr, y_pred_arr, pos_label="search", zero_division=0)), 4),
        "f1_info": round(float(f1_score(y_true_arr, y_pred_arr, pos_label="info", zero_division=0)), 4),
        "roc_auc": roc_auc,
        "labels": label_list,
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_true_arr, y_pred_arr, labels=label_list, zero_division=0, output_dict=True
        ),
    }


def evaluate_confidence_thresholds(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    confidences: Sequence[float],
    thresholds: Sequence[float] = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90),
) -> pd.DataFrame:
    """Measure coverage and selective accuracy/F1 across confidence thresholds."""
    y_t = np.asarray(list(y_true))
    y_p = np.asarray(list(y_pred))
    conf = np.asarray(list(confidences), dtype=float)

    rows: list[dict[str, Any]] = []
    n = max(len(y_t), 1)
    for thr in thresholds:
        mask = conf >= thr
        covered = int(mask.sum())
        if covered == 0:
            acc = np.nan
            f1 = np.nan
        else:
            acc = float(accuracy_score(y_t[mask], y_p[mask]))
            f1 = float(f1_score(y_t[mask], y_p[mask], average="macro", zero_division=0))
        rows.append(
            {
                "threshold": round(float(thr), 2),
                "coverage": round(covered / n, 4),
                "covered_queries": covered,
                "flagged_for_review": int(n - covered),
                "selective_accuracy": round(acc, 4) if not np.isnan(acc) else None,
                "selective_f1_macro": round(f1, 4) if not np.isnan(f1) else None,
            }
        )
    return pd.DataFrame(rows)


def plot_confusion_matrix(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] = config.INTENT_LABELS,
    title: str = "Intent Classifier Confusion Matrix",
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Plot a seaborn heatmap confusion matrix for intent predictions."""
    label_list = list(labels)
    cm = confusion_matrix(list(y_true), list(y_pred), labels=label_list)
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=label_list,
        yticklabels=label_list,
        cbar=False,
        ax=ax,
    )
    ax.set_xlabel("Predicted Intent")
    ax.set_ylabel("True Intent")
    ax.set_title(title)
    return ax
