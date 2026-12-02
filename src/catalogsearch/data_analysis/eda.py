"""Reusable exploratory data analysis tables and plots for CatalogSearch."""

from __future__ import annotations

import re
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from catalogsearch import config

MODEL_NUMBER_RE = re.compile(r"\b(?:[a-z]+\d+[a-z\d-]*|\d+[a-z]+[a-z\d-]*|\d{3,5}(?:gb|tb|mah|w|hz)?)\b", re.I)
PRICE_MENTION_RE = re.compile(r"(\$\s?\d+|\bunder\s+\$?\d+|\bbudget\b|\bcheap\b)", re.I)


def catalog_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Return high-level summary statistics for the product catalog."""
    prices = pd.to_numeric(df.get("price"), errors="coerce")
    return {
        "total_products": int(len(df)),
        "unique_product_ids": int(df["product_id"].nunique()) if "product_id" in df else 0,
        "raw_categories": int(df["category"].nunique()) if "category" in df else 0,
        "unique_brands": int(df["brand"].dropna().replace("", np.nan).dropna().nunique()) if "brand" in df else 0,
        "sources": int(df["source"].nunique()) if "source" in df else 0,
        "median_price": float(prices.median()) if prices.notna().any() else None,
        "mean_price": float(prices.mean()) if prices.notna().any() else None,
        "min_price": float(prices.min()) if prices.notna().any() else None,
        "max_price": float(prices.max()) if prices.notna().any() else None,
    }


def missing_values_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Count missing, empty-string, or empty-collection values per column."""
    rows: list[dict[str, Any]] = []
    n = max(len(df), 1)
    for col in df.columns:
        series = df[col]
        is_missing = series.isna() | series.map(
            lambda v: v in ("", "[]", "{}", [], {}) or (isinstance(v, str) and v.strip() == "")
        )
        missing_count = int(is_missing.sum())
        rows.append(
            {
                "column": col,
                "missing_count": missing_count,
                "missing_pct": round(100.0 * missing_count / n, 2),
                "non_missing": int(len(df) - missing_count),
            }
        )
    return pd.DataFrame(rows).sort_values("missing_count", ascending=False).reset_index(drop=True)


def price_quality_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize price quantiles and anomalies by category."""
    work = df.copy()
    work["price"] = pd.to_numeric(work["price"], errors="coerce")
    grouped = (
        work.groupby("category")["price"]
        .agg(
            count="size",
            missing=lambda s: int(s.isna().sum()),
            min="min",
            median="median",
            p95=lambda s: float(s.quantile(0.95)) if s.notna().any() else np.nan,
            max="max",
        )
        .sort_values("count", ascending=False)
    )
    return grouped


def compute_query_characteristics(intent_df: pd.DataFrame) -> pd.DataFrame:
    """Extract interpretable linguistic features from labelled queries for EDA."""
    df = intent_df.copy()
    queries = df["query"].astype(str)

    def _first_word(text: str) -> str:
        tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
        return tokens[0] if tokens else ""

    def _intent_word_count(text: str) -> int:
        tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
        return sum(1 for tok in tokens if tok in config.INTENT_SIGNAL_WORDS)

    df["char_len"] = queries.str.len()
    df["word_count"] = queries.str.split().str.len()
    df["has_question_mark"] = queries.str.contains(r"\?", regex=True)
    df["starts_with_question_word"] = queries.map(
        lambda q: _first_word(q) in config.QUESTION_STARTER_WORDS
    )
    df["intent_word_count"] = queries.map(_intent_word_count)
    df["has_model_or_spec"] = queries.map(lambda q: bool(MODEL_NUMBER_RE.search(q)))
    df["has_price_cue"] = queries.map(lambda q: bool(PRICE_MENTION_RE.search(q)))
    return df


def plot_missing_values(df: pd.DataFrame, ax: plt.Axes | None = None) -> plt.Axes:
    """Horizontal bar chart of missing-value percentages per column."""
    summary = missing_values_summary(df)
    summary = summary[summary["missing_count"] > 0].sort_values("missing_pct")
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))
    if summary.empty:
        ax.text(0.5, 0.5, "No missing values detected", ha="center", va="center")
        ax.set_axis_off()
        return ax
    sns.barplot(data=summary, y="column", x="missing_pct", color="#d95f02", ax=ax)
    ax.set_title("Missing / Empty Values by Column (%)")
    ax.set_xlabel("Missing (%)")
    ax.set_ylabel("")
    return ax


def plot_price_distribution(df: pd.DataFrame, max_price: float = 3000.0, ax: plt.Axes | None = None) -> plt.Axes:
    """Histogram + KDE of product prices capped at max_price for readability."""
    prices = pd.to_numeric(df["price"], errors="coerce").dropna()
    clipped = prices[(prices > 0) & (prices <= max_price)]
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(clipped, bins=40, kde=True, color="steelblue", ax=ax)
    ax.set_title(f"Product Price Distribution (USD, <= ${max_price:,.0f})")
    ax.set_xlabel("Price (USD)")
    ax.set_ylabel("Product Count")
    return ax


def plot_intent_distribution(intent_df: pd.DataFrame, ax: plt.Axes | None = None) -> plt.Axes:
    """Bar chart of intent label counts."""
    counts = intent_df["label"].value_counts().reindex(list(config.INTENT_LABELS), fill_value=0)
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(x=counts.index, y=counts.values, hue=counts.index, palette="Set2", legend=False, ax=ax)
    ax.set_title("Intent Label Distribution")
    ax.set_xlabel("Intent Label")
    ax.set_ylabel("Query Count")
    for idx, val in enumerate(counts.values):
        ax.text(idx, val + max(counts.values) * 0.02, str(int(val)), ha="center", fontweight="bold")
    return ax


def plot_query_characteristics(intent_df: pd.DataFrame) -> plt.Figure:
    """Multi-panel comparison of query length and signal indicators by intent label."""
    features = compute_query_characteristics(intent_df)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    sns.boxplot(data=features, x="label", y="word_count", hue="label", palette="Set2", legend=False, ax=axes[0])
    axes[0].set_title("Word Count by Intent")
    axes[0].set_xlabel("Intent")
    axes[0].set_ylabel("Words")

    rates = (
        features.groupby("label")[["has_question_mark", "starts_with_question_word", "has_model_or_spec"]]
        .mean()
        .mul(100)
        .reset_index()
        .melt(id_vars="label", var_name="signal", value_name="pct")
    )
    sns.barplot(data=rates, x="signal", y="pct", hue="label", palette="Set2", ax=axes[1])
    axes[1].set_title("Linguistic Signal Rate (%)")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Queries (%)")
    axes[1].tick_params(axis="x", rotation=18)

    sns.boxplot(
        data=features,
        x="label",
        y="intent_word_count",
        hue="label",
        palette="Set2",
        legend=False,
        ax=axes[2],
    )
    axes[2].set_title("Intent Signal Words per Query")
    axes[2].set_xlabel("Intent")
    axes[2].set_ylabel("Signal Word Count")

    fig.tight_layout()
    return fig
