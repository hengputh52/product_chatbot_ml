"""End-to-end evaluation script for the ML intent classifier and IR retrieval methods."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import pandas as pd

from catalogsearch import config
from catalogsearch.data_collection.label_queries import load_intent_dataset
from catalogsearch.deployment.predict import classify_intent
from catalogsearch.deployment.retrieval import retrieve
from catalogsearch.evaluation.classifier_metrics import (
    compute_classifier_metrics,
    evaluate_confidence_thresholds,
)
from catalogsearch.evaluation.ir_metrics import evaluate_ir_rankings, load_relevance_judgments
from catalogsearch.training.train_classifier import train_and_compare_models


def evaluate_benchmark_intent(
    benchmark_path: Path = config.BENCHMARK_QUERIES_PATH,
) -> dict[str, Any]:
    """Evaluate the active deployed classifier on benchmark_queries.json."""
    items = json.loads(benchmark_path.read_text(encoding="utf-8"))
    y_true = [item["intent"] for item in items]
    preds = [classify_intent(item["query"]) for item in items]
    y_pred = [p["label"] for p in preds]
    confs = [p["confidence"] for p in preds]

    metrics = compute_classifier_metrics(y_true, y_pred)
    metrics["mean_confidence"] = round(sum(confs) / max(len(confs), 1), 4)
    metrics["threshold_sweep"] = evaluate_confidence_thresholds(y_true, y_pred, confs).to_dict(
        orient="records"
    )
    return metrics


def evaluate_all_ir_methods(
    qrels_path: Path = config.RELEVANCE_JUDGMENTS_PATH,
    methods: tuple[str, ...] = config.RETRIEVAL_METHODS,
    top_k: int = 10,
) -> pd.DataFrame:
    """Benchmark TF-IDF, BM25, dense, and hybrid retrieval on relevance_judgments.csv."""
    qrels = load_relevance_judgments(qrels_path)
    rows: list[dict[str, Any]] = []
    for method in methods:
        rankings = {
            query: [item["product_id"] for item in retrieve(query, method=method, top_k=top_k)]
            for query in qrels
        }
        scores = evaluate_ir_rankings(rankings, qrels, ks=config.IR_EVAL_KS)
        rows.append({"method": method, **scores})
    return pd.DataFrame(rows)


def run_full_evaluation(
    report_path: Path = config.EVALUATION_REPORT_PATH,
) -> dict[str, Any]:
    """Run classifier CV/held-out + benchmark + IR evaluations and write JSON report."""
    config.ensure_directories()
    intent_df = load_intent_dataset()
    model_comparison = train_and_compare_models(intent_df)
    benchmark_metrics = evaluate_benchmark_intent()
    ir_df = evaluate_all_ir_methods()

    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "classifier_model_comparison": model_comparison["comparison"].to_dict(orient="records"),
        "benchmark_classifier_metrics": benchmark_metrics,
        "ir_metrics": ir_df.to_dict(orient="records"),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for full system evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate classifier and IR retrieval methods.")
    parser.add_argument("--output", type=Path, default=config.EVALUATION_REPORT_PATH)
    args = parser.parse_args(argv)

    report = run_full_evaluation(report_path=args.output)
    print("=== Classifier Model Comparison ===")
    print(pd.DataFrame(report["classifier_model_comparison"]).to_string(index=False))
    print("\n=== Benchmark Classifier Metrics ===")
    bm = report["benchmark_classifier_metrics"]
    print(
        f"Accuracy={bm['accuracy']:.4f} | F1(macro)={bm['f1_macro']:.4f} | "
        f"Mean Confidence={bm['mean_confidence']:.4f}"
    )
    print("\n=== IR Retrieval Metrics ===")
    print(pd.DataFrame(report["ir_metrics"]).to_string(index=False))
    print(f"\nReport written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
