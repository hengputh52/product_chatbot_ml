"""Append-only query logger capturing intent, confidence, route, and latency."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import pandas as pd

from catalogsearch import config


def log_query_event(
    query: str,
    intent: str,
    confidence: float,
    latency_ms: float,
    session_id: str = "default",
    route: str | None = None,
    log_path: Path = config.QUERY_LOG_PATH,
    timestamp: str | None = None,
) -> dict[str, Any]:
    """Append a single routed query record to logs/query_logs.jsonl."""
    event = {
        "timestamp": timestamp or datetime.now(timezone.utc).isoformat(),
        "session_id": str(session_id),
        "query": str(query),
        "intent": str(intent),
        "confidence": round(float(confidence), 4),
        "route": route or ("retrieval" if intent == "search" else "rag"),
        "latency_ms": round(float(latency_ms), 2),
        "low_confidence": bool(float(confidence) < config.LOW_CONFIDENCE_THRESHOLD),
    }
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(event, ensure_ascii=False) + "\n")
    return event


def load_query_logs(log_path: Path = config.QUERY_LOG_PATH) -> pd.DataFrame:
    """Read JSONL query logs into a typed pandas DataFrame."""
    columns = [
        "timestamp",
        "session_id",
        "query",
        "intent",
        "confidence",
        "route",
        "latency_ms",
        "low_confidence",
    ]
    if not log_path.exists():
        return pd.DataFrame(columns=columns)

    rows: list[dict[str, Any]] = []
    with log_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rows.append(json.loads(stripped))
            except json.JSONDecodeError:
                continue

    if not rows:
        return pd.DataFrame(columns=columns)

    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce")
    df["latency_ms"] = pd.to_numeric(df["latency_ms"], errors="coerce")
    return df


def summarize_query_logs(df: pd.DataFrame) -> dict[str, Any]:
    """Compute top-level operational summary metrics over query logs."""
    if df.empty:
        return {
            "total_queries": 0,
            "intent_counts": {"search": 0, "info": 0},
            "search_ratio": None,
            "mean_confidence": None,
            "low_confidence_count": 0,
            "low_confidence_rate": 0.0,
            "p50_latency_ms": None,
            "p95_latency_ms": None,
        }

    counts = df["intent"].value_counts().to_dict()
    total = int(len(df))
    search_count = int(counts.get("search", 0))
    low_mask = df["confidence"] < config.LOW_CONFIDENCE_THRESHOLD
    low_count = int(low_mask.sum())

    return {
        "total_queries": total,
        "intent_counts": {
            "search": search_count,
            "info": int(counts.get("info", 0)),
        },
        "search_ratio": round(search_count / total, 4),
        "mean_confidence": round(float(df["confidence"].mean()), 4),
        "low_confidence_count": low_count,
        "low_confidence_rate": round(low_count / total, 4),
        "p50_latency_ms": round(float(df["latency_ms"].median()), 2),
        "p95_latency_ms": round(float(df["latency_ms"].quantile(0.95)), 2),
    }
