"""Train, compare, tune, and version the ML query-intent classifier."""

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
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from catalogsearch import config
from catalogsearch.data_collection.label_queries import load_intent_dataset
from catalogsearch.evaluation.classifier_metrics import compute_classifier_metrics
from catalogsearch.preprocessing.features import build_feature_pipeline, split_intent_dataset

MODEL_NAMES: tuple[str, ...] = ("logistic_regression", "svm", "random_forest")


def _make_estimator(model_name: str, random_state: int = config.RANDOM_STATE):
    """Instantiate a classifier estimator by name."""
    name = model_name.lower()
    if name == "logistic_regression":
        return LogisticRegression(
            C=1.0,
            max_iter=1000,
            class_weight="balanced",
            random_state=random_state,
        )
    if name == "svm":
        base = LinearSVC(C=1.0, class_weight="balanced", random_state=random_state)
        return CalibratedClassifierCV(estimator=base, cv=3, method="sigmoid")
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            class_weight="balanced",
            random_state=random_state,
        )
    raise ValueError(f"Unknown model_name '{model_name}'. Expected one of {MODEL_NAMES}.")


def build_classifier_pipeline(
    model_name: str = "logistic_regression",
    use_embeddings: bool = False,
    random_state: int = config.RANDOM_STATE,
) -> Pipeline:
    """Build an end-to-end sklearn Pipeline (features -> classifier)."""
    return Pipeline(
        [
            ("features", build_feature_pipeline(use_embeddings=use_embeddings)),
            ("clf", _make_estimator(model_name=model_name, random_state=random_state)),
        ]
    )


def train_and_compare_models(
    df: pd.DataFrame,
    model_names: tuple[str, ...] = MODEL_NAMES,
    use_embeddings: bool = False,
    test_size: float = config.TEST_SIZE,
    random_state: int = config.RANDOM_STATE,
) -> dict[str, Any]:
    """Train Logistic Regression baseline + SVM + Random Forest and compare CV & test metrics."""
    X_train, X_test, y_train, y_test = split_intent_dataset(
        df, test_size=test_size, random_state=random_state
    )

    min_class_count = int(y_train.value_counts().min())
    cv_splits = max(2, min(config.CV_FOLDS, min_class_count))
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)

    results: list[dict[str, Any]] = []
    fitted_models: dict[str, Pipeline] = {}

    for name in model_names:
        pipe = build_classifier_pipeline(
            model_name=name,
            use_embeddings=use_embeddings,
            random_state=random_state,
        )
        cv_scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=["accuracy", "f1_macro"],
            n_jobs=1,
        )
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test) if hasattr(pipe, "predict_proba") else None
        classes = list(pipe.classes_)
        test_metrics = compute_classifier_metrics(y_test, y_pred, y_proba=y_proba, classes=classes)

        fitted_models[name] = pipe
        results.append(
            {
                "model": name,
                "cv_accuracy_mean": round(float(np.mean(cv_scores["test_accuracy"])), 4),
                "cv_accuracy_std": round(float(np.std(cv_scores["test_accuracy"])), 4),
                "cv_f1_macro_mean": round(float(np.mean(cv_scores["test_f1_macro"])), 4),
                "cv_f1_macro_std": round(float(np.std(cv_scores["test_f1_macro"])), 4),
                "test_accuracy": test_metrics["accuracy"],
                "test_f1_macro": test_metrics["f1_macro"],
                "test_precision_macro": test_metrics["precision_macro"],
                "test_recall_macro": test_metrics["recall_macro"],
                "test_roc_auc": test_metrics["roc_auc"],
            }
        )

    comparison_df = pd.DataFrame(results).sort_values(
        by=["cv_f1_macro_mean", "test_f1_macro"], ascending=False
    ).reset_index(drop=True)
    best_name = str(comparison_df.iloc[0]["model"])

    return {
        "comparison": comparison_df,
        "models": fitted_models,
        "best_model_name": best_name,
        "best_model": fitted_models[best_name],
        "split": {
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
        },
    }


def tune_classifier(
    X_train: pd.Series,
    y_train: pd.Series,
    model_name: str = "logistic_regression",
    use_embeddings: bool = False,
    random_state: int = config.RANDOM_STATE,
) -> tuple[Pipeline, dict[str, Any]]:
    """Run stratified GridSearchCV for the selected classifier family."""
    pipe = build_classifier_pipeline(
        model_name=model_name,
        use_embeddings=use_embeddings,
        random_state=random_state,
    )
    param_grids: dict[str, dict[str, list[Any]]] = {
        "logistic_regression": {
            "clf__C": [0.25, 1.0, 4.0, 10.0],
        },
        "svm": {
            "clf__estimator__C": [0.25, 1.0, 4.0],
        },
        "random_forest": {
            "clf__n_estimators": [100, 200],
            "clf__max_depth": [None, 8, 16],
        },
    }
    grid = param_grids.get(model_name, {})
    min_class_count = int(pd.Series(y_train).value_counts().min())
    cv_splits = max(2, min(config.CV_FOLDS, min_class_count))
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)

    search = GridSearchCV(
        pipe,
        param_grid=grid,
        scoring="f1_macro",
        cv=cv,
        n_jobs=1,
        refit=True,
    )
    search.fit(X_train, y_train)
    info = {
        "model_name": model_name,
        "best_params": search.best_params_,
        "best_cv_f1_macro": round(float(search.best_score_), 4),
    }
    return search.best_estimator_, info


def save_model_artifact(
    pipeline: Pipeline,
    model_name: str,
    metrics: dict[str, Any] | None = None,
    models_dir: Path = config.MODELS_DIR,
) -> Path:
    """Save a versioned classifier artifact with UTC timestamp and update latest.json."""
    models_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    stem = f"intent_classifier_{model_name}_{timestamp}"
    model_path = models_dir / f"{stem}.joblib"
    meta_path = models_dir / f"{stem}.json"

    joblib.dump(pipeline, model_path)
    metadata = {
        "model_file": model_path.name,
        "model_name": model_name,
        "created_at_utc": timestamp,
        "classes": list(pipeline.classes_) if hasattr(pipeline, "classes_") else list(config.INTENT_LABELS),
        "metrics": metrics or {},
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    pointer_path = models_dir / "latest.json"
    pointer_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return model_path


def load_latest_model(models_dir: Path = config.MODELS_DIR) -> tuple[Pipeline, dict[str, Any]]:
    """Load the most recently saved classifier model and its metadata."""
    pointer_path = models_dir / "latest.json"
    if pointer_path.exists():
        meta = json.loads(pointer_path.read_text(encoding="utf-8"))
        candidate = models_dir / meta["model_file"]
        if candidate.exists():
            return joblib.load(candidate), meta

    candidates = sorted(models_dir.glob("intent_classifier_*.joblib"))
    if not candidates:
        raise FileNotFoundError(
            f"No saved classifier model found in {models_dir}. Run `python -m catalogsearch.training.train_classifier` first."
        )
    latest_path = candidates[-1]
    meta_path = latest_path.with_suffix(".json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {"model_file": latest_path.name}
    return joblib.load(latest_path), meta


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint: train models, tune best model, refit, and save versioned artifact."""
    parser = argparse.ArgumentParser(description="Train and version the intent classifier.")
    parser.add_argument("--data", type=Path, default=config.INTENT_QUERIES_PATH)
    parser.add_argument("--models-dir", type=Path, default=config.MODELS_DIR)
    parser.add_argument(
        "--model",
        type=str,
        choices=["auto", *MODEL_NAMES],
        default="auto",
        help="Model family to tune & save ('auto' picks best CV F1).",
    )
    parser.add_argument(
        "--use-embeddings",
        action="store_true",
        help="Include sentence-transformer embeddings in the feature union.",
    )
    args = parser.parse_args(argv)

    df = load_intent_dataset(args.data)
    print(f"Loaded {len(df)} labelled queries ({df['label'].value_counts().to_dict()})")

    comparison_out = train_and_compare_models(df, use_embeddings=args.use_embeddings)
    print("\nModel Comparison (CV + Held-out Test):")
    print(comparison_out["comparison"].to_string(index=False))

    chosen_name = comparison_out["best_model_name"] if args.model == "auto" else args.model
    split = comparison_out["split"]
    tuned_model, tune_info = tune_classifier(
        split["X_train"],
        split["y_train"],
        model_name=chosen_name,
        use_embeddings=args.use_embeddings,
    )
    y_pred = tuned_model.predict(split["X_test"])
    y_proba = tuned_model.predict_proba(split["X_test"]) if hasattr(tuned_model, "predict_proba") else None
    test_metrics = compute_classifier_metrics(
        split["y_test"], y_pred, y_proba=y_proba, classes=list(tuned_model.classes_)
    )
    print(f"\nTuned '{chosen_name}': params={tune_info['best_params']} | test_f1={test_metrics['f1_macro']:.4f}")

    # Refit tuned hyperparameters on the full dataset before persisting for production inference
    tuned_model.fit(df["query"].astype(str), df["label"].astype(str))
    saved_path = save_model_artifact(
        tuned_model,
        model_name=chosen_name,
        metrics={
            "tuning": tune_info,
            "held_out_test": {
                k: v for k, v in test_metrics.items() if k != "classification_report"
            },
            "train_rows": int(len(df)),
        },
        models_dir=args.models_dir,
    )
    print(f"Saved versioned classifier -> {saved_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
