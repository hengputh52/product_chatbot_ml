"""Unit tests for query logging and drift monitoring."""

from __future__ import annotations

from pathlib import Path

from catalogsearch.monitoring.drift import (
    detect_drift,
    flag_low_confidence_queries,
    intent_distribution_over_time,
)
from catalogsearch.monitoring.query_logger import (
    load_query_logs,
    log_query_event,
    summarize_query_logs,
)


def test_query_logger_roundtrip_and_summary(tmp_path: Path):
    log_path = tmp_path / "query_logs.jsonl"
    log_query_event("iphone 15 pro", "search", 0.94, 12.5, session_id="u1", log_path=log_path)
    log_query_event("best charger?", "info", 0.61, 45.2, session_id="u2", log_path=log_path)

    df = load_query_logs(log_path)
    assert len(df) == 2
    summary = summarize_query_logs(df)
    assert summary["total_queries"] == 2
    assert summary["intent_counts"] == {"search": 1, "info": 1}
    assert summary["low_confidence_count"] == 1


def test_drift_detection_healthy_vs_drifted(tmp_path: Path):
    healthy_log = tmp_path / "healthy.jsonl"
    for i in range(10):
        log_query_event(
            f"product {i}", "search", 0.90, 10.0, log_path=healthy_log,
            timestamp=f"2026-11-01T10:{i:02d}:00+00:00",
        )
        log_query_event(
            f"question {i}?", "info", 0.88, 30.0, log_path=healthy_log,
            timestamp=f"2026-11-02T10:{i:02d}:00+00:00",
        )

    df_healthy = load_query_logs(healthy_log)
    res_healthy = detect_drift(df_healthy)
    assert res_healthy["drift_detected"] is False
    assert res_healthy["status"] == "healthy"

    over_time = intent_distribution_over_time(df_healthy, freq="D")
    assert len(over_time) == 2

    # Simulate severe intent skew + confidence drop
    drifted_log = tmp_path / "drifted.jsonl"
    for i in range(20):
        log_query_event(
            f"ambiguous query {i}",
            "info" if i < 18 else "search",
            0.58,
            25.0,
            log_path=drifted_log,
        )
    df_drifted = load_query_logs(drifted_log)
    res_drifted = detect_drift(df_drifted)
    assert res_drifted["drift_detected"] is True
    assert res_drifted["retrain_recommended"] is True
    flagged = flag_low_confidence_queries(df_drifted)
    assert len(flagged) == 20
