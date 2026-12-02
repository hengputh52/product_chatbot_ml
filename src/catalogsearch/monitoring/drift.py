"""Monitor intent-mix drift, confidence decay, and flag uncertain queries for relabelling."""

from __future__ import annotations

from typing import Any

import pandas as pd

from catalogsearch import config


def flag_low_confidence_queries(
    logs_df: pd.DataFrame,
    threshold: float = config.LOW_CONFIDENCE_THRESHOLD,
) -> pd.DataFrame:
    """Return unique low-confidence queries sorted from lowest to highest confidence."""
    if logs_df.empty:
        return pd.DataFrame(columns=["timestamp", "query", "intent", "confidence", "session_id"])

    flagged = logs_df[logs_df["confidence"] < threshold].copy()
    if flagged.empty:
        return flagged[["timestamp", "query", "intent", "confidence", "session_id"]]

    return (
        flagged.sort_values("confidence", ascending=True)
        .drop_duplicates(subset=["query"], keep="first")
        .reset_index(drop=True)
    )


def intent_distribution_over_time(
    logs_df: pd.DataFrame,
    freq: str = "D",
) -> pd.DataFrame:
    """Aggregate query counts and mean confidence by time bucket and intent."""
    if logs_df.empty:
        return pd.DataFrame(columns=["bucket", "search", "info", "total", "search_ratio", "mean_confidence"])

    work = logs_df.dropna(subset=["timestamp"]).copy()
    if work.empty:
        return pd.DataFrame(columns=["bucket", "search", "info", "total", "search_ratio", "mean_confidence"])

    work["bucket"] = work["timestamp"].dt.tz_convert("UTC").dt.floor(freq)
    pivot = (
        work.groupby(["bucket", "intent"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=list(config.INTENT_LABELS), fill_value=0)
    )
    pivot["total"] = pivot["search"] + pivot["info"]
    pivot["search_ratio"] = (pivot["search"] / pivot["total"].clip(lower=1)).round(4)
    pivot["mean_confidence"] = work.groupby("bucket")["confidence"].mean().round(4)
    return pivot.reset_index()


def detect_drift(
    logs_df: pd.DataFrame,
    baseline_search_ratio: float = config.BASELINE_SEARCH_RATIO,
    baseline_mean_confidence: float = config.BASELINE_MEAN_CONFIDENCE,
    intent_shift_threshold: float = config.DRIFT_INTENT_SHIFT_THRESHOLD,
    confidence_drop_threshold: float = config.DRIFT_CONFIDENCE_DROP_THRESHOLD,
    low_conf_rate_threshold: float = config.DRIFT_LOW_CONFIDENCE_RATE_THRESHOLD,
    min_samples: int = config.MIN_LOGS_FOR_DRIFT,
) -> dict[str, Any]:
    """Check recent query logs for intent-mix shift or confidence degradation."""
    total = int(len(logs_df))
    if total < min_samples:
        return {
            "status": "insufficient_data",
            "drift_detected": False,
            "retrain_recommended": False,
            "sample_count": total,
            "reasons": [f"Need at least {min_samples} logged queries to evaluate drift (have {total})."],
            "metrics": {},
        }

    search_ratio = float((logs_df["intent"] == "search").mean())
    mean_confidence = float(logs_df["confidence"].mean())
    low_conf_rate = float((logs_df["confidence"] < config.LOW_CONFIDENCE_THRESHOLD).mean())

    intent_shift = abs(search_ratio - baseline_search_ratio)
    confidence_drop = baseline_mean_confidence - mean_confidence

    reasons: list[str] = []
    if intent_shift > intent_shift_threshold:
        reasons.append(
            f"Intent mix shifted by {intent_shift:.2%} "
            f"(search_ratio={search_ratio:.2%} vs baseline={baseline_search_ratio:.2%})."
        )
    if confidence_drop > confidence_drop_threshold:
        reasons.append(
            f"Mean confidence dropped by {confidence_drop:.3f} "
            f"(current={mean_confidence:.3f} vs baseline={baseline_mean_confidence:.3f})."
        )
    if low_conf_rate > low_conf_rate_threshold:
        reasons.append(
            f"Low-confidence query rate is {low_conf_rate:.2%} "
            f"(exceeds threshold {low_conf_rate_threshold:.2%})."
        )

    drift_detected = len(reasons) > 0
    return {
        "status": "drift_detected" if drift_detected else "healthy",
        "drift_detected": drift_detected,
        "retrain_recommended": drift_detected,
        "sample_count": total,
        "reasons": reasons or ["No statistically significant drift detected."],
        "metrics": {
            "search_ratio": round(search_ratio, 4),
            "baseline_search_ratio": round(baseline_search_ratio, 4),
            "intent_shift": round(intent_shift, 4),
            "mean_confidence": round(mean_confidence, 4),
            "baseline_mean_confidence": round(baseline_mean_confidence, 4),
            "confidence_drop": round(confidence_drop, 4),
            "low_confidence_rate": round(low_conf_rate, 4),
        },
    }
