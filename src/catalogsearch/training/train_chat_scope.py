"""Train, compare, calibrate, evaluate, and version Model 1 (6-class Chat Scope & Mode Classifier).

CLI usage::

    python -m catalogsearch.training.train_chat_scope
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from catalogsearch import config
from catalogsearch.preprocessing.chat_features import build_chat_scope_feature_pipeline

MODEL_NAMES: tuple[str, ...] = ("logistic_regression", "svm", "random_forest")
CALIBRATION_CV_FOLDS: int = 5
IN_DOMAIN_SCOPE_LABELS: frozenset[str] = frozenset({"specific_product", "comparison", "general_shopping"})


def load_chat_scope_dataset(path: Path = config.CHAT_SCOPE_QUERIES_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    if not {"query", "label"}.issubset(df.columns):
        raise ValueError(f"Dataset at {path} must contain 'query' and 'label' columns.")
    df = df[["query", "label"]].dropna().copy()
    df["query"] = df["query"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    invalid = sorted(set(df["label"]) - set(config.CHAT_SCOPE_LABELS))
    if invalid:
        raise ValueError(f"Unexpected chat_scope labels {invalid}; expected subset of {config.CHAT_SCOPE_LABELS}")
    return df.reset_index(drop=True)


def _make_base_estimator(model_name: str, random_state: int = config.RANDOM_STATE):
    name = model_name.lower()
    if name == "logistic_regression":
        return LogisticRegression(C=2.0, max_iter=1500, class_weight="balanced", random_state=random_state)
    if name == "svm":
        return LinearSVC(C=1.0, class_weight="balanced", random_state=random_state)
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=250,
            max_depth=None,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=1,
        )
    raise ValueError(f"Unknown model_name '{model_name}'. Expected one of {MODEL_NAMES}.")


def build_chat_scope_pipeline(
    model_name: str = "svm",
    calibrate: bool = True,
    random_state: int = config.RANDOM_STATE,
) -> Pipeline:
    base = _make_base_estimator(model_name=model_name, random_state=random_state)
    clf = (
        CalibratedClassifierCV(estimator=base, cv=CALIBRATION_CV_FOLDS, method="sigmoid", ensemble=False)
        if (calibrate or model_name.lower() == "svm")
        else base
    )
    return Pipeline([("features", build_chat_scope_feature_pipeline()), ("clf", clf)])


def _multiclass_calibration_metrics(
    y_true: list[str] | pd.Series,
    proba: np.ndarray,
    classes: list[str],
    n_bins: int = 10,
) -> dict[str, float]:
    y = np.asarray([str(v) for v in y_true])
    proba = np.asarray(proba, dtype=float)
    class_to_idx = {c: idx for idx, c in enumerate(classes)}
    one_hot = np.zeros_like(proba)
    for row_i, lbl in enumerate(y):
        if lbl in class_to_idx:
            one_hot[row_i, class_to_idx[lbl]] = 1.0
    brier = float(np.mean(np.sum((proba - one_hot) ** 2, axis=1)))

    confidence = proba.max(axis=1)
    preds = np.asarray(classes)[proba.argmax(axis=1)]
    correct = (preds == y).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (confidence >= lo) & (confidence <= hi if hi == 1.0 else confidence < hi)
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(correct[mask])) - float(np.mean(confidence[mask])))
    return {"brier_multiclass": round(brier, 4), "ece": round(ece, 4)}


def compute_multiclass_metrics(
    y_true: list[str] | pd.Series,
    y_pred: list[str] | np.ndarray,
    proba: np.ndarray | None = None,
    classes: list[str] | None = None,
) -> dict[str, Any]:
    labels = list(classes or config.CHAT_SCOPE_LABELS)
    y_t = [str(v) for v in y_true]
    y_p = [str(v) for v in y_pred]
    prec, rec, f1, sup = precision_recall_fscore_support(y_t, y_p, labels=labels, zero_division=0)
    per_class = {
        lbl: {
            "precision": round(float(p), 4),
            "recall": round(float(r), 4),
            "f1": round(float(f), 4),
            "support": int(s),
        }
        for lbl, p, r, f, s in zip(labels, prec, rec, f1, sup)
    }
    out: dict[str, Any] = {
        "accuracy": round(float(accuracy_score(y_t, y_p)), 4),
        "f1_macro": round(float(f1_score(y_t, y_p, average="macro", zero_division=0)), 4),
        "f1_weighted": round(float(f1_score(y_t, y_p, average="weighted", zero_division=0)), 4),
        "labels": labels,
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_t, y_p, labels=labels).tolist(),
    }
    if proba is not None and classes is not None:
        out["calibration"] = _multiclass_calibration_metrics(y_t, proba, list(classes))
    return out


def train_and_compare_chat_scope_models(
    df: pd.DataFrame,
    model_names: tuple[str, ...] = MODEL_NAMES,
    test_size: float = 0.20,
    cv_folds: int = config.CV_FOLDS,
    random_state: int = config.RANDOM_STATE,
) -> dict[str, Any]:
    X_train, X_test, y_train, y_test = train_test_split(
        df["query"].astype(str),
        df["label"].astype(str),
        test_size=test_size,
        stratify=df["label"].astype(str),
        random_state=random_state,
    )
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    rows: list[dict[str, Any]] = []
    fitted: dict[str, Pipeline] = {}
    details: dict[str, dict[str, Any]] = {}

    for name in model_names:
        pipe = build_chat_scope_pipeline(model_name=name, calibrate=True, random_state=random_state)
        cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=("accuracy", "f1_macro"), n_jobs=1)
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        proba = pipe.predict_proba(X_test)
        classes = [str(c) for c in pipe.classes_]
        metrics = compute_multiclass_metrics(y_test, preds, proba=proba, classes=classes)
        fitted[name] = pipe
        details[name] = metrics
        rows.append(
            {
                "model": name,
                "cv_accuracy_mean": round(float(np.mean(cv_res["test_accuracy"])), 4),
                "cv_f1_macro_mean": round(float(np.mean(cv_res["test_f1_macro"])), 4),
                "test_accuracy": metrics["accuracy"],
                "test_f1_macro": metrics["f1_macro"],
                "ece": metrics["calibration"]["ece"],
            }
        )

    comparison_df = pd.DataFrame(rows).sort_values(
        ["test_f1_macro", "cv_f1_macro_mean"], ascending=False
    ).reset_index(drop=True)
    best_name = str(comparison_df.iloc[0]["model"])
    return {
        "comparison": comparison_df,
        "best_model_name": best_name,
        "best_pipeline": fitted[best_name],
        "test_details": details,
        "split": {"X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test},
    }


def tune_chat_scope_model(
    X_train: pd.Series,
    y_train: pd.Series,
    model_name: str,
    cv_folds: int = 5,
    random_state: int = config.RANDOM_STATE,
) -> tuple[Pipeline, dict[str, Any]]:
    pipe = build_chat_scope_pipeline(model_name=model_name, calibrate=True, random_state=random_state)
    prefix = "clf__estimator__" if isinstance(pipe.named_steps["clf"], CalibratedClassifierCV) else "clf__"
    grids: dict[str, dict[str, list[Any]]] = {
        "logistic_regression": {f"{prefix}C": [0.5, 1.0, 2.0, 4.0, 8.0]},
        "svm": {f"{prefix}C": [0.25, 0.5, 1.0, 2.0, 4.0]},
        "random_forest": {
            f"{prefix}n_estimators": [200, 350],
            f"{prefix}max_depth": [None, 24],
        },
    }
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    search = GridSearchCV(pipe, param_grid=grids[model_name], scoring="f1_macro", cv=cv, n_jobs=1, refit=True)
    search.fit(X_train, y_train)
    best_params = {k.removeprefix(prefix): v for k, v in search.best_params_.items()}
    return search.best_estimator_, {
        "model_name": model_name,
        "best_params": best_params,
        "best_cv_f1_macro": round(float(search.best_score_), 4),
    }


def evaluate_benchmark_in_domain_recall(model: Pipeline) -> dict[str, Any]:
    """Verify the trained ML scope classifier keeps benchmark electronics queries in-domain."""
    if not config.BENCHMARK_QUERIES_PATH.exists():
        return {}
    bench = json.loads(config.BENCHMARK_QUERIES_PATH.read_text(encoding="utf-8"))
    queries = [str(b["query"]) for b in bench]
    preds = [str(p) for p in model.predict(queries)]
    in_domain = [p in IN_DOMAIN_SCOPE_LABELS for p in preds]
    misses = [
        {"query": q, "predicted": p}
        for q, p, ok in zip(queries, preds, in_domain)
        if not ok
    ]
    return {
        "n_benchmark": len(queries),
        "in_domain_recall": round(float(sum(in_domain)) / max(len(queries), 1), 4),
        "class_breakdown": {
            lbl: preds.count(lbl) for lbl in config.CHAT_SCOPE_LABELS if preds.count(lbl) > 0
        },
        "out_of_domain_misses": misses,
    }


def save_chat_scope_artifact(
    model: Pipeline,
    model_name: str,
    metrics: dict[str, Any] | None = None,
    models_dir: Path = config.MODELS_DIR,
) -> Path:
    models_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    model_file = f"chat_scope_{model_name}_{timestamp}.joblib"
    model_path = models_dir / model_file
    joblib.dump(model, model_path, compress=3)

    metadata = {
        "model_file": model_file,
        "model_name": model_name,
        "created_at_utc": timestamp,
        "classes": [str(c) for c in model.classes_],
        "confidence_threshold": config.CHAT_SCOPE_CONFIDENCE_THRESHOLD,
        "metrics": metrics or {},
    }
    (models_dir / f"chat_scope_{model_name}_{timestamp}.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    (models_dir / config.LATEST_CHAT_SCOPE_POINTER.name).write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return model_path


def load_latest_chat_scope_model(models_dir: Path = config.MODELS_DIR) -> tuple[Pipeline, dict[str, Any]]:
    pointer = models_dir / config.LATEST_CHAT_SCOPE_POINTER.name
    if not pointer.exists():
        raise FileNotFoundError(f"No trained chat scope model pointer found at {pointer}.")
    metadata = json.loads(pointer.read_text(encoding="utf-8"))
    model_path = models_dir / metadata["model_file"]
    if not model_path.exists():
        raise FileNotFoundError(f"Chat scope model artifact missing: {model_path}")
    return joblib.load(model_path), metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & version the 6-class ML Chat Scope & Mode Classifier.")
    parser.add_argument("--data", type=Path, default=config.CHAT_SCOPE_QUERIES_PATH)
    parser.add_argument("--models-dir", type=Path, default=config.MODELS_DIR)
    args = parser.parse_args()

    df = load_chat_scope_dataset(args.data)
    comp = train_and_compare_chat_scope_models(df)
    best_name = comp["best_model_name"]
    split = comp["split"]

    tuned, tuning_info = tune_chat_scope_model(split["X_train"], split["y_train"], model_name=best_name)
    test_preds = tuned.predict(split["X_test"])
    test_proba = tuned.predict_proba(split["X_test"])
    held_out = compute_multiclass_metrics(
        split["y_test"], test_preds, proba=test_proba, classes=[str(c) for c in tuned.classes_]
    )

    # Fit final calibrated model on 100% of training dataset using tuned hyperparameters
    final_model = build_chat_scope_pipeline(model_name=best_name, calibrate=True)
    prefix = "clf__estimator__" if isinstance(final_model.named_steps["clf"], CalibratedClassifierCV) else "clf__"
    final_model.set_params(**{f"{prefix}{k}": v for k, v in tuning_info["best_params"].items()})
    final_model.fit(df["query"].astype(str), df["label"].astype(str))

    bench_check = evaluate_benchmark_in_domain_recall(final_model)
    metrics_payload = {
        "train_rows": int(len(df)),
        "model_comparison": comp["comparison"].to_dict(orient="records"),
        "tuning": tuning_info,
        "held_out_test": held_out,
        "benchmark_in_domain": bench_check,
    }
    saved = save_chat_scope_artifact(final_model, model_name=best_name, metrics=metrics_payload, models_dir=args.models_dir)
    print(f"Saved Model 1 (Chat Scope & Mode Classifier): {saved}")
    print("\nModel Comparison:")
    print(comp["comparison"].to_string(index=False))
    print(f"\nTuned {best_name} ({tuning_info['best_params']}): held-out Acc={held_out['accuracy']:.4f}, Macro-F1={held_out['f1_macro']:.4f}, ECE={held_out['calibration']['ece']:.4f}")
    print("Per-class F1:", {k: v["f1"] for k, v in held_out["per_class"].items()})
    print("Disjoint Benchmark Check:", bench_check)


if __name__ == "__main__":
    main()
