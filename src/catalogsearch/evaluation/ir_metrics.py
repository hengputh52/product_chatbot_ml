"""Information Retrieval evaluation metrics: nDCG@k, MAP, P@k, R@k, and MRR."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from catalogsearch import config


def precision_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    """Fraction of top-k retrieved documents that are relevant."""
    if k <= 0:
        return 0.0
    top = retrieved[:k]
    if not top:
        return 0.0
    hits = sum(1 for doc_id in top if doc_id in relevant)
    return hits / float(k)


def recall_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    """Fraction of all relevant documents captured within the top-k results."""
    if not relevant or k <= 0:
        return 0.0
    top = retrieved[:k]
    hits = sum(1 for doc_id in top if doc_id in relevant)
    return hits / float(len(relevant))


def average_precision(retrieved: Sequence[str], relevant: set[str]) -> float:
    """Average Precision (AP) for a single query."""
    if not relevant:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            hits += 1
            precision_sum += hits / float(rank)
    return precision_sum / float(len(relevant))


def mean_average_precision(
    rankings_by_query: Mapping[str, Sequence[str]],
    relevant_by_query: Mapping[str, set[str]],
) -> float:
    """Mean Average Precision (MAP) across queries."""
    scores = [
        average_precision(rankings_by_query.get(q, []), rel)
        for q, rel in relevant_by_query.items()
        if rel
    ]
    return float(np.mean(scores)) if scores else 0.0


def reciprocal_rank(retrieved: Sequence[str], relevant: set[str]) -> float:
    """Reciprocal rank of the first relevant document."""
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            return 1.0 / float(rank)
    return 0.0


def mean_reciprocal_rank(
    rankings_by_query: Mapping[str, Sequence[str]],
    relevant_by_query: Mapping[str, set[str]],
) -> float:
    """Mean Reciprocal Rank (MRR) across queries."""
    scores = [
        reciprocal_rank(rankings_by_query.get(q, []), rel)
        for q, rel in relevant_by_query.items()
        if rel
    ]
    return float(np.mean(scores)) if scores else 0.0


def dcg_at_k(relevances: Sequence[float], k: int) -> float:
    """Discounted Cumulative Gain using 2^rel - 1 gain formula."""
    if k <= 0:
        return 0.0
    total = 0.0
    for rank, rel in enumerate(relevances[:k], start=1):
        gain = (2.0 ** float(rel)) - 1.0
        discount = math.log2(rank + 1.0)
        total += gain / discount
    return total


def ndcg_at_k(
    retrieved: Sequence[str],
    relevance_map: Mapping[str, float],
    k: int,
) -> float:
    """Normalized Discounted Cumulative Gain at rank k for graded relevance (0-3)."""
    if k <= 0 or not relevance_map:
        return 0.0
    actual_rels = [float(relevance_map.get(doc_id, 0.0)) for doc_id in retrieved[:k]]
    ideal_rels = sorted((float(v) for v in relevance_map.values() if v > 0), reverse=True)
    idcg = dcg_at_k(ideal_rels, k)
    if idcg <= 0.0:
        return 0.0
    return dcg_at_k(actual_rels, k) / idcg


def load_relevance_judgments(
    path: Path = config.RELEVANCE_JUDGMENTS_PATH,
) -> dict[str, dict[str, int]]:
    """Load relevance_judgments.csv into {query: {product_id: relevance_grade}}."""
    df = pd.read_csv(path)
    qrels: dict[str, dict[str, int]] = {}
    for _, row in df.iterrows():
        q = str(row["query"]).strip()
        pid = str(row["product_id"]).strip()
        rel = int(row["relevance"])
        qrels.setdefault(q, {})[pid] = rel
    return qrels


def evaluate_ir_rankings(
    rankings_by_query: Mapping[str, Sequence[str]],
    qrels: Mapping[str, Mapping[str, float]],
    ks: Sequence[int] = config.IR_EVAL_KS,
    relevance_threshold: float = 1.0,
) -> dict[str, float]:
    """Compute aggregate IR metrics (MAP, MRR, P@k, R@k, nDCG@k) across a set of queries."""
    relevant_sets = {
        q: {pid for pid, rel in rels.items() if rel >= relevance_threshold}
        for q, rels in qrels.items()
    }
    queries = [q for q, rels in relevant_sets.items() if rels]
    if not queries:
        return {"MAP": 0.0, "MRR": 0.0}

    metrics: dict[str, float] = {
        "MAP": round(mean_average_precision(rankings_by_query, relevant_sets), 4),
        "MRR": round(mean_reciprocal_rank(rankings_by_query, relevant_sets), 4),
    }
    for k in ks:
        p_scores = [precision_at_k(rankings_by_query.get(q, []), relevant_sets[q], k) for q in queries]
        r_scores = [recall_at_k(rankings_by_query.get(q, []), relevant_sets[q], k) for q in queries]
        n_scores = [ndcg_at_k(rankings_by_query.get(q, []), qrels[q], k) for q in queries]
        metrics[f"P@{k}"] = round(float(np.mean(p_scores)), 4)
        metrics[f"R@{k}"] = round(float(np.mean(r_scores)), 4)
        metrics[f"nDCG@{k}"] = round(float(np.mean(n_scores)), 4)
    return metrics
