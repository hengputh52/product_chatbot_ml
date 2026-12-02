"""Utilities and CLI to manage labelled intent queries (search vs info)."""

from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

from catalogsearch import config

VALID_LABELS: frozenset[str] = frozenset(config.INTENT_LABELS)


def load_intent_dataset(path: Path = config.INTENT_QUERIES_PATH) -> pd.DataFrame:
    """Load intent_queries.csv and validate required columns and labels."""
    if not path.exists():
        return pd.DataFrame(columns=["query", "label"])

    df = pd.read_csv(path)
    if not {"query", "label"}.issubset(df.columns):
        raise ValueError(f"{path} must contain 'query' and 'label' columns.")

    df = df[["query", "label"]].dropna().copy()
    df["query"] = df["query"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df = df[df["query"] != ""]
    invalid = set(df["label"].unique()) - VALID_LABELS
    if invalid:
        raise ValueError(f"Invalid labels in {path}: {sorted(invalid)}. Expected {sorted(VALID_LABELS)}.")
    return df.reset_index(drop=True)


def save_intent_dataset(df: pd.DataFrame, path: Path = config.INTENT_QUERIES_PATH) -> Path:
    """Persist deduplicated intent dataset to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cleaned = df[["query", "label"]].copy()
    cleaned["query"] = cleaned["query"].astype(str).str.strip()
    cleaned["label"] = cleaned["label"].astype(str).str.strip().str.lower()
    cleaned = cleaned.drop_duplicates(subset=["query"], keep="last").reset_index(drop=True)
    cleaned.to_csv(path, index=False)
    return path


def add_labeled_query(
    query: str,
    label: str,
    path: Path = config.INTENT_QUERIES_PATH,
) -> pd.DataFrame:
    """Add or update a single labelled query in intent_queries.csv."""
    clean_query = query.strip()
    clean_label = label.strip().lower()
    if not clean_query:
        raise ValueError("Query cannot be empty.")
    if clean_label not in VALID_LABELS:
        raise ValueError(f"Label must be one of {sorted(VALID_LABELS)}, got '{label}'.")

    df = load_intent_dataset(path)
    new_row = pd.DataFrame([{"query": clean_query, "label": clean_label}])
    df = pd.concat([df, new_row], ignore_index=True)
    save_intent_dataset(df, path)
    return load_intent_dataset(path)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for adding labelled queries."""
    parser = argparse.ArgumentParser(description="Add labelled queries to intent_queries.csv.")
    parser.add_argument("--query", type=str, help="User query string.")
    parser.add_argument(
        "--label",
        type=str,
        choices=list(config.INTENT_LABELS),
        help="Intent label ('search' or 'info').",
    )
    parser.add_argument(
        "--path",
        type=Path,
        default=config.INTENT_QUERIES_PATH,
        help="Path to intent_queries.csv.",
    )
    args = parser.parse_args(argv)

    if args.query and args.label:
        df = add_labeled_query(args.query, args.label, path=args.path)
        print(f"Saved '{args.query}' -> {args.label}. Dataset now has {len(df)} rows.")
        return 0

    df = load_intent_dataset(args.path)
    print(f"Current dataset ({args.path}): {len(df)} rows")
    print(df["label"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
