"""Train, compare, calibrate, evaluate, and version Model 2 (ML LTR Product Relevance Reranker).

Trains a calibrated binary relevance classifier P(relevant | query, product) on:
  - Graded human relevance judgments (`data/labeled/relevance_judgments.csv`, y=1 if relevance >= 2)
  - Hard negatives from off-topic / non-electronic queries paired with their top lexical IR hits (y=0)

Strictly uses query-grouped splits (`GroupShuffleSplit` + `GroupKFold`) so no query leaks
between training, calibration, threshold selection, and evaluation.

CLI usage::

    python -m catalogsearch.training.train_reranker
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from catalogsearch import config
from catalogsearch.deployment.retrieval import ProductRetriever
from catalogsearch.evaluation.ir_metrics import evaluate_ir_rankings
from catalogsearch.preprocessing.ltr_features import (
    LTR_FEATURE_NAMES,
    extract_ltr_features,
    prepare_query_lexical_context,
)

MODEL_NAMES: tuple[str, ...] = ("logistic_regression", "random_forest", "gradient_boosting")
HARD_NEGATIVE_QUERIES: tuple[str, ...] = (
    "nike running shoes under $120",
    "adidas sneakers size 10",
    "breville bes870xl espresso machine",
    "vitamix a3500 blender",
    "dyson v15 vacuum cleaner",
    "toyota camry 2024 price",
    "wooden dining table for 6",
    "leather handbag under $200",
    "organic dog food 20 lb",
    "vitamin d3 5000 iu tablets",
    "gaming chair with lumbar support",
    "best surfboard under $500",
    "patagonia fleece jacket men",
    "stainless steel frying pan",
    "apple pie recipe easy",
    "rolex submariner automatic watch",
    "fender stratocaster electric guitar",
    "paper spiral notebook college ruled",
    "mountain bike hydraulic brakes",
    "skincare retinol serum for face",
    "lego star wars millennium falcon",
    "blood pressure monitor upper arm",
    "samsung refrigerator french door",
    "sony playstation controller mug",
)


def _build_base_estimator(model_name: str, random_state: int = config.RANDOM_STATE) -> Pipeline:
    name = model_name.lower()
    if name == "logistic_regression":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=0.25,
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        )
    if name == "random_forest":
        return Pipeline(
            [
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=220,
                        max_depth=7,
                        min_samples_leaf=4,
                        class_weight="balanced",
                        random_state=random_state,
                        n_jobs=1,
                    ),
                ),
            ]
        )
    if name == "gradient_boosting":
        # Monotonicity constraint (+1 on every relevance feature) prevents small-sample tree inversions
        return Pipeline(
            [
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_iter=100,
                        max_depth=3,
                        learning_rate=0.05,
                        min_samples_leaf=20,
                        l2_regularization=5.0,
                        monotonic_cst=[1] * len(LTR_FEATURE_NAMES),
                        random_state=random_state,
                    ),
                ),
            ]
        )
    raise ValueError(f"Unknown reranker model_name '{model_name}'. Expected one of {MODEL_NAMES}.")


def build_ltr_training_frame(
    qrels_path: Path = config.RELEVANCE_JUDGMENTS_PATH,
    retriever: ProductRetriever | None = None,
    hard_negatives_per_query: int = 8,
    include_hard_negatives: bool = True,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Build feature matrix X and metadata DataFrame from qrels + off-topic hard negatives."""
    active_retriever = retriever or ProductRetriever()
    bundle = active_retriever._ensure_loaded()
    products = bundle["products"]
    by_id = {str(p["product_id"]): p for p in products}

    qrels = pd.read_csv(qrels_path)
    required = {"query_id", "query", "product_id", "relevance"}
    missing = required - set(qrels.columns)
    if missing:
        raise ValueError(f"qrels at {qrels_path} missing required columns: {sorted(missing)}")

    rows: list[dict[str, Any]] = []
    feature_blocks: list[np.ndarray] = []

    for qid, group in qrels.groupby("query_id", sort=True):
        query = str(group["query"].iloc[0])
        cands: list[dict[str, Any]] = []
        valid_rows: list[tuple[str, int]] = []
        for _, r in group.iterrows():
            pid = str(r["product_id"])
            prod = by_id.get(pid)
            if prod is None:
                continue
            cands.append(prod)
            valid_rows.append((pid, int(r["relevance"])))
        if not cands:
            continue

        # Augment brand-specific qrels queries with same-category wrong-brand hard negatives
        # so the reranker learns strong within-category precision (e.g., Apple MacBook vs LG Gram).
        q_ctx = prepare_query_lexical_context(query, active_retriever, bundle=bundle)
        q_cat = q_ctx["constraints"].get("category")
        q_brand = q_ctx["constraints"].get("brand")
        extra_neg_cands: list[dict[str, Any]] = []
        if include_hard_negatives and q_cat and q_brand:
            existing_pids = {pid for pid, _ in valid_rows}
            req_brand_low = q_brand.casefold()
            same_cat_wrong_brand = [
                (float(q_ctx["hybrid_lexical"][i]), p)
                for i, p in enumerate(products)
                if str(p.get("product_id")) not in existing_pids
                and str(p.get("category") or "").lower() == q_cat.lower()
                and str(p.get("brand") or "").strip().casefold() != req_brand_low
                and req_brand_low not in str(p.get("title") or "").lower()
            ]
            same_cat_wrong_brand.sort(key=lambda pair: pair[0], reverse=True)
            extra_neg_cands = [p for _, p in same_cat_wrong_brand[:4]]

        all_cands = cands + extra_neg_cands
        feats = extract_ltr_features(query, all_cands, active_retriever, bundle=bundle, query_ctx=q_ctx)
        feature_blocks.append(feats)
        for (pid, rel), feat_row in zip(valid_rows, feats[: len(valid_rows)]):
            rows.append(
                {
                    "query_id": int(qid),
                    "query": query,
                    "product_id": pid,
                    "relevance": rel,
                    "y": int(rel >= 2),
                    "is_hard_negative": False,
                    "is_synthetic_neg": False,
                    "hybrid_lexical_score": float(feat_row[2]),
                }
            )
        for prod, feat_row in zip(extra_neg_cands, feats[len(valid_rows) :]):
            rows.append(
                {
                    "query_id": int(qid),
                    "query": query,
                    "product_id": str(prod["product_id"]),
                    "relevance": 0,
                    "y": 0,
                    "is_hard_negative": False,
                    "is_synthetic_neg": True,
                    "hybrid_lexical_score": float(feat_row[2]),
                }
            )

    if include_hard_negatives:
        for idx, neg_query in enumerate(HARD_NEGATIVE_QUERIES, start=1):
            ctx = prepare_query_lexical_context(neg_query, active_retriever, bundle=bundle)
            hybrid_scores = ctx["hybrid_lexical"]
            top_indices = np.argsort(-hybrid_scores, kind="stable")[:hard_negatives_per_query]
            cands = [products[int(i)] for i in top_indices]
            if not cands:
                continue
            feats = extract_ltr_features(neg_query, cands, active_retriever, bundle=bundle, query_ctx=ctx)
            feature_blocks.append(feats)
            for prod, feat_row in zip(cands, feats):
                rows.append(
                    {
                        "query_id": -idx,
                        "query": neg_query,
                        "product_id": str(prod["product_id"]),
                        "relevance": 0,
                        "y": 0,
                        "is_hard_negative": True,
                        "is_synthetic_neg": True,
                        "hybrid_lexical_score": float(feat_row[2]),
                    }
                )

    meta_df = pd.DataFrame(rows)
    X = np.vstack(feature_blocks).astype(np.float32) if feature_blocks else np.zeros((0, len(LTR_FEATURE_NAMES)), dtype=np.float32)
    return meta_df, X


def _binary_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(probs, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p >= lo) & (p <= hi if hi == 1.0 else p < hi)
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return round(ece, 4)


def _fit_calibrated_grouped(
    model_name: str,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    random_state: int = config.RANDOM_STATE,
) -> CalibratedClassifierCV:
    unique_groups = np.unique(groups)
    folds = min(n_splits, len(unique_groups))
    gkf = GroupKFold(n_splits=max(2, folds))
    splits = list(gkf.split(X, y, groups))
    base = _build_base_estimator(model_name, random_state=random_state)
    cal = CalibratedClassifierCV(estimator=base, cv=splits, method="sigmoid", ensemble=False)
    cal.fit(X, y)
    return cal


def _grouped_oof_probabilities(
    model_name: str,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    random_state: int = config.RANDOM_STATE,
) -> np.ndarray:
    unique_groups = np.unique(groups)
    folds = min(n_splits, len(unique_groups))
    gkf = GroupKFold(n_splits=max(2, folds))
    oof = np.zeros(len(y), dtype=np.float64)
    for tr_idx, va_idx in gkf.split(X, y, groups):
        cal = _fit_calibrated_grouped(
            model_name,
            X[tr_idx],
            y[tr_idx],
            groups[tr_idx],
            n_splits=min(4, max(2, folds - 1)),
            random_state=random_state,
        )
        oof[va_idx] = cal.predict_proba(X[va_idx])[:, 1]
    return oof


def _ranking_metrics_from_scores(
    meta_df: pd.DataFrame,
    scores: np.ndarray,
    ks: tuple[int, ...] = (5, 10),
) -> dict[str, float]:
    """Evaluate nDCG@k, P@k, MRR on graded human qrels queries (excluding synthetic negatives)."""
    qrels_mask = ~meta_df["is_hard_negative"].to_numpy(dtype=bool)
    if "is_synthetic_neg" in meta_df.columns:
        qrels_mask = qrels_mask & (~meta_df["is_synthetic_neg"].to_numpy(dtype=bool))
    sub = meta_df.loc[qrels_mask].copy()
    sub["_score"] = np.asarray(scores, dtype=float)[qrels_mask]
    if sub.empty:
        return {}

    rankings: dict[str, list[str]] = {}
    qrels_dict: dict[str, dict[str, int]] = {}
    for query, grp in sub.groupby("query", sort=False):
        ordered = grp.sort_values("_score", ascending=False, kind="mergesort")
        rankings[str(query)] = ordered["product_id"].astype(str).tolist()
        qrels_dict[str(query)] = {
            str(pid): int(rel) for pid, rel in zip(grp["product_id"], grp["relevance"])
        }
    return evaluate_ir_rankings(rankings, qrels_dict, ks=ks)


def _select_optimal_thresholds(
    meta_df: pd.DataFrame,
    oof_probs: np.ndarray,
) -> tuple[float, float, dict[str, Any]]:
    """Select tau_item (per-product F1 optimal) and tau_query (query-level gate) from OOF probs."""
    y = meta_df["y"].to_numpy(dtype=int)
    qrels_mask = ~meta_df["is_hard_negative"].to_numpy(dtype=bool)

    best_tau_item = 0.50
    best_item_score = -1.0
    best_item_stats: dict[str, float] = {}
    for thr in np.arange(0.20, 0.81, 0.02):
        preds_all = (oof_probs >= thr).astype(int)
        f1_all = float(f1_score(y, preds_all, zero_division=0))
        rec_qrels = float(recall_score(y[qrels_mask], preds_all[qrels_mask], zero_division=0)) if np.any(qrels_mask) else 1.0
        prec_all = float(precision_score(y, preds_all, zero_division=0))
        # Favor high overall F1 while protecting qrels recall >= 0.85
        obj = f1_all if rec_qrels >= 0.85 else f1_all - 0.5 * (0.85 - rec_qrels)
        if obj > best_item_score:
            best_item_score = obj
            best_tau_item = round(float(thr), 2)
            best_item_stats = {
                "oof_f1": round(f1_all, 4),
                "oof_precision": round(prec_all, 4),
                "oof_qrels_recall": round(rec_qrels, 4),
            }

    # Query-level max_prob separates real shopping queries from off-topic hard negatives
    work = meta_df[["query_id", "is_hard_negative"]].copy()
    work["prob"] = oof_probs
    per_q = work.groupby("query_id", as_index=False).agg(
        max_prob=("prob", "max"),
        is_hard_negative=("is_hard_negative", "first"),
    )
    pos_max = per_q.loc[~per_q["is_hard_negative"], "max_prob"].to_numpy(dtype=float)
    neg_max = per_q.loc[per_q["is_hard_negative"], "max_prob"].to_numpy(dtype=float)

    best_tau_query = best_tau_item
    best_q_stats: dict[str, float] = {}
    if len(pos_max) > 0 and len(neg_max) > 0:
        upper_bound = max(0.25, min(best_tau_item, 0.55))
        grid = [round(float(t), 2) for t in np.arange(0.15, upper_bound + 0.001, 0.02)]
        scored_grid: list[tuple[float, float, float, float]] = []
        for thr in grid:
            pos_recall = float(np.mean(pos_max >= thr))
            neg_reject = float(np.mean(neg_max < thr))
            # Strongly prioritize keeping real shopping queries (>= 97% recall) while rejecting hard negatives
            obj = 0.70 * pos_recall + 0.30 * neg_reject
            if pos_recall < 0.97:
                obj -= 0.75 * (0.97 - pos_recall)
            scored_grid.append((obj, thr, pos_recall, neg_reject))
        best_q_obj = max(item[0] for item in scored_grid)
        plateau = [item for item in scored_grid if abs(item[0] - best_q_obj) <= 1e-6]
        mid_item = plateau[len(plateau) // 2]
        best_tau_query = mid_item[1]
        best_q_stats = {
            "oof_in_domain_query_recall": round(mid_item[2], 4),
            "oof_hard_negative_rejection": round(mid_item[3], 4),
            "oof_optimal_plateau": [plateau[0][1], plateau[-1][1]],
            "oof_pos_min_max_prob": round(float(np.min(pos_max)), 4),
            "oof_neg_max_max_prob": round(float(np.max(neg_max)), 4),
        }

    tau_query = round(min(float(best_tau_query), float(best_tau_item)), 2)
    return best_tau_item, tau_query, {**best_item_stats, **best_q_stats}


def _extract_feature_importances(
    cal_model: CalibratedClassifierCV,
    X_ref: np.ndarray | None = None,
    y_ref: np.ndarray | None = None,
) -> dict[str, float]:
    """Extract normalized feature importance weights from the underlying pipeline (or permutation importance)."""
    try:
        inner = cal_model.calibrated_classifiers_[0].estimator
        clf = inner.named_steps.get("clf") if isinstance(inner, Pipeline) else inner
        if hasattr(clf, "feature_importances_"):
            raw = np.asarray(clf.feature_importances_, dtype=float)
        elif hasattr(clf, "coef_"):
            raw = np.abs(np.asarray(clf.coef_, dtype=float).ravel())
        elif X_ref is not None and y_ref is not None and len(X_ref) > 0:
            perm = permutation_importance(
                cal_model, X_ref, y_ref, scoring="roc_auc", n_repeats=5, random_state=config.RANDOM_STATE
            )
            raw = np.maximum(np.asarray(perm.importances_mean, dtype=float), 0.0)
        else:
            return {}
        total = float(np.sum(raw))
        if total <= 1e-12:
            return {}
        norm = raw / total
        return {name: round(float(val), 4) for name, val in zip(LTR_FEATURE_NAMES, norm)}
    except Exception:
        return {}


def _split_train_test_grouped(
    meta_df: pd.DataFrame,
    test_size: float = 0.25,
    random_state: int = config.RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Split qrels queries and hard-negative queries separately by query_id (zero leakage)."""
    qrels_idx = np.flatnonzero(~meta_df["is_hard_negative"].to_numpy(dtype=bool))
    neg_idx = np.flatnonzero(meta_df["is_hard_negative"].to_numpy(dtype=bool))

    gss_q = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    q_tr_rel, q_te_rel = next(gss_q.split(qrels_idx, groups=meta_df.iloc[qrels_idx]["query_id"].to_numpy()))
    train_indices = [qrels_idx[q_tr_rel]]
    test_indices = [qrels_idx[q_te_rel]]

    if len(neg_idx) > 0 and meta_df.iloc[neg_idx]["query_id"].nunique() >= 4:
        gss_n = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        n_tr_rel, n_te_rel = next(gss_n.split(neg_idx, groups=meta_df.iloc[neg_idx]["query_id"].to_numpy()))
        train_indices.append(neg_idx[n_tr_rel])
        test_indices.append(neg_idx[n_te_rel])
    elif len(neg_idx) > 0:
        train_indices.append(neg_idx)

    return np.concatenate(train_indices), np.concatenate(test_indices)


def train_and_compare_rerankers(
    meta_df: pd.DataFrame,
    X: np.ndarray,
    *,
    random_state: int = config.RANDOM_STATE,
) -> dict[str, Any]:
    """Compare Logistic Regression, Random Forest, and Gradient Boosting with query-grouped CV."""
    train_idx, test_idx = _split_train_test_grouped(meta_df, test_size=0.25, random_state=random_state)
    y = meta_df["y"].to_numpy(dtype=int)
    groups = meta_df["query_id"].to_numpy()

    X_train, y_train, g_train = X[train_idx], y[train_idx], groups[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]
    train_meta = meta_df.iloc[train_idx].reset_index(drop=True)
    test_meta = meta_df.iloc[test_idx].reset_index(drop=True)

    baseline_test_ir = _ranking_metrics_from_scores(test_meta, test_meta["hybrid_lexical_score"].to_numpy())
    baseline_all_ir = _ranking_metrics_from_scores(meta_df, meta_df["hybrid_lexical_score"].to_numpy())

    comparison_rows: list[dict[str, Any]] = []
    fitted_test_models: dict[str, CalibratedClassifierCV] = {}
    oof_train_by_model: dict[str, np.ndarray] = {}
    test_probs_by_model: dict[str, np.ndarray] = {}

    for name in MODEL_NAMES:
        oof_train = _grouped_oof_probabilities(name, X_train, y_train, g_train, n_splits=5, random_state=random_state)
        cal_model = _fit_calibrated_grouped(name, X_train, y_train, g_train, n_splits=5, random_state=random_state)
        test_probs = cal_model.predict_proba(X_test)[:, 1]

        oof_ir = _ranking_metrics_from_scores(train_meta, oof_train)
        test_ir = _ranking_metrics_from_scores(test_meta, test_probs)
        test_preds = (test_probs >= 0.50).astype(int)

        comparison_rows.append(
            {
                "model": name,
                "oof_roc_auc": round(float(roc_auc_score(y_train, oof_train)), 4),
                "oof_pr_auc": round(float(average_precision_score(y_train, oof_train)), 4),
                "oof_ndcg@5": round(float(oof_ir.get("nDCG@5", 0.0)), 4),
                "oof_ece": _binary_ece(y_train, oof_train),
                "test_roc_auc": round(float(roc_auc_score(y_test, test_probs)), 4),
                "test_pr_auc": round(float(average_precision_score(y_test, test_probs)), 4),
                "test_f1": round(float(f1_score(y_test, test_preds, zero_division=0)), 4),
                "test_ndcg@5": round(float(test_ir.get("nDCG@5", 0.0)), 4),
                "test_p@5": round(float(test_ir.get("P@5", 0.0)), 4),
                "test_mrr": round(float(test_ir.get("MRR", 0.0)), 4),
                "test_brier": round(float(brier_score_loss(y_test, test_probs)), 4),
                "test_ece": _binary_ece(y_test, test_probs),
            }
        )
        fitted_test_models[name] = cal_model
        oof_train_by_model[name] = oof_train
        test_probs_by_model[name] = test_probs

    comp_df = pd.DataFrame(comparison_rows)
    comp_df["_selection_score"] = (
        0.40 * comp_df["oof_roc_auc"]
        + 0.30 * comp_df["oof_pr_auc"]
        + 0.30 * comp_df["oof_ndcg@5"]
        - 0.50 * comp_df["oof_ece"]
    )
    comp_df = comp_df.sort_values(
        by=["_selection_score", "oof_roc_auc", "oof_ndcg@5"],
        ascending=False,
    ).drop(columns=["_selection_score"]).reset_index(drop=True)
    best_name = str(comp_df.iloc[0]["model"])

    # Learn tau_item & tau_query purely from training OOF probabilities (zero test leakage)
    tau_item, tau_query, threshold_oof_stats = _select_optimal_thresholds(
        train_meta, oof_train_by_model[best_name]
    )

    # Evaluate learned thresholds on held-out test set
    best_test_probs = test_probs_by_model[best_name]
    best_test_preds = (best_test_probs >= tau_item).astype(int)
    test_ir = _ranking_metrics_from_scores(test_meta, best_test_probs)

    # Query-level held-out gate metrics
    test_q_df = test_meta[["query_id", "is_hard_negative"]].copy()
    test_q_df["prob"] = best_test_probs
    per_q_test = test_q_df.groupby("query_id", as_index=False).agg(
        max_prob=("prob", "max"),
        is_hard_negative=("is_hard_negative", "first"),
    )
    pos_test = per_q_test.loc[~per_q_test["is_hard_negative"], "max_prob"].to_numpy(dtype=float)
    neg_test = per_q_test.loc[per_q_test["is_hard_negative"], "max_prob"].to_numpy(dtype=float)

    held_out_metrics = {
        "n_test_rows": int(len(test_meta)),
        "n_test_qrels_queries": int(len(pos_test)),
        "n_test_hard_negative_queries": int(len(neg_test)),
        "roc_auc": round(float(roc_auc_score(y_test, best_test_probs)), 4),
        "pr_auc": round(float(average_precision_score(y_test, best_test_probs)), 4),
        "f1_at_tau_item": round(float(f1_score(y_test, best_test_preds, zero_division=0)), 4),
        "precision_at_tau_item": round(float(precision_score(y_test, best_test_preds, zero_division=0)), 4),
        "recall_at_tau_item": round(float(recall_score(y_test, best_test_preds, zero_division=0)), 4),
        "brier_score": round(float(brier_score_loss(y_test, best_test_probs)), 4),
        "ece": _binary_ece(y_test, best_test_probs),
        "in_domain_query_recall_at_tau_query": round(float(np.mean(pos_test >= tau_query)), 4) if len(pos_test) else 1.0,
        "hard_negative_rejection_at_tau_query": round(float(np.mean(neg_test < tau_query)), 4) if len(neg_test) else 1.0,
        "ranking_baseline_lexical": baseline_test_ir,
        "ranking_ml_reranker": test_ir,
    }

    # Full 5-fold grouped OOF evaluation across all 40 qrels queries for full-corpus lift visibility
    full_oof_probs = _grouped_oof_probabilities(best_name, X, y, groups, n_splits=5, random_state=random_state)
    full_oof_ir = _ranking_metrics_from_scores(meta_df, full_oof_probs)

    # Fit final production calibrated model on 100% of training data (grouped CV calibration)
    final_model = _fit_calibrated_grouped(best_name, X, y, groups, n_splits=5, random_state=random_state)
    feature_importances = _extract_feature_importances(fitted_test_models[best_name], X_test, y_test)

    return {
        "best_model_name": best_name,
        "final_model": final_model,
        "comparison": comp_df,
        "tau_item": tau_item,
        "tau_query": tau_query,
        "threshold_oof_stats": threshold_oof_stats,
        "held_out_test": held_out_metrics,
        "full_40q_oof_comparison": {
            "baseline_lexical": baseline_all_ir,
            "ml_reranker_oof": full_oof_ir,
            "oof_roc_auc": round(float(roc_auc_score(y, full_oof_probs)), 4),
            "oof_pr_auc": round(float(average_precision_score(y, full_oof_probs)), 4),
            "oof_ece": _binary_ece(y, full_oof_probs),
        },
        "feature_importances": feature_importances,
    }


def save_reranker_artifact(
    model: Any,
    model_name: str,
    *,
    tau_item: float,
    tau_query: float,
    metrics: dict[str, Any] | None = None,
    models_dir: Path = config.MODELS_DIR,
) -> Path:
    models_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    model_path = models_dir / f"relevance_reranker_{model_name}_{ts}.joblib"
    joblib.dump(model, model_path, compress=3)

    metadata = {
        "model_file": model_path.name,
        "model_name": model_name,
        "created_at_utc": ts,
        "feature_names": list(LTR_FEATURE_NAMES),
        "tau_item": float(tau_item),
        "tau_query": float(tau_query),
        "metrics": metrics or {},
    }
    meta_path = models_dir / f"relevance_reranker_{model_name}_{ts}.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (models_dir / config.LATEST_RERANKER_POINTER.name).write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return model_path


def load_latest_reranker(models_dir: Path = config.MODELS_DIR) -> tuple[Any, dict[str, Any]]:
    pointer = models_dir / config.LATEST_RERANKER_POINTER.name
    if not pointer.exists():
        raise FileNotFoundError(f"No trained relevance reranker pointer found at {pointer}.")
    metadata = json.loads(pointer.read_text(encoding="utf-8"))
    model_path = models_dir / metadata["model_file"]
    if not model_path.exists():
        raise FileNotFoundError(f"Relevance reranker artifact missing: {model_path}")
    return joblib.load(model_path), metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train Model 2 (ML LTR Product Relevance Reranker).")
    parser.add_argument("--qrels", type=Path, default=config.RELEVANCE_JUDGMENTS_PATH)
    parser.add_argument("--models-dir", type=Path, default=config.MODELS_DIR)
    args = parser.parse_args(argv)

    config.ensure_directories()
    meta_df, X = build_ltr_training_frame(qrels_path=args.qrels)
    out = train_and_compare_rerankers(meta_df, X)

    metrics = {
        "train_rows": int(len(meta_df)),
        "qrels_rows": int((~meta_df["is_hard_negative"]).sum()),
        "hard_negative_rows": int(meta_df["is_hard_negative"].sum()),
        "unique_queries": int(meta_df["query_id"].nunique()),
        "model_comparison": out["comparison"].to_dict(orient="records"),
        "threshold_selection_oof": out["threshold_oof_stats"],
        "held_out_test": out["held_out_test"],
        "full_40q_oof_comparison": out["full_40q_oof_comparison"],
        "feature_importances": out["feature_importances"],
    }
    saved = save_reranker_artifact(
        out["final_model"],
        out["best_model_name"],
        tau_item=out["tau_item"],
        tau_query=out["tau_query"],
        metrics=metrics,
        models_dir=args.models_dir,
    )

    print(f"Saved Model 2 (LTR Relevance Reranker): {saved}")
    print("\nModel Comparison (Query-Grouped CV + Held-Out):")
    print(out["comparison"].to_string(index=False))
    print(
        f"\nSelected: {out['best_model_name']} | tau_item={out['tau_item']} | tau_query={out['tau_query']}"
    )
    print(f"Held-out test: {out['held_out_test']}")
    print(f"Full 40-query OOF lift: {out['full_40q_oof_comparison']}")
    print(f"Top feature importances: {out['feature_importances']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
