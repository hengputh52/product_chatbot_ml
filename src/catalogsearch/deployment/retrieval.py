"""Classical and dense Information Retrieval: TF-IDF cosine, BM25, Dense, and Hybrid."""

from __future__ import annotations

from pathlib import Path
import math
import re
from typing import Any

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

from catalogsearch import config
from catalogsearch.preprocessing.text_pipeline import preprocess_text, preprocess_tokens
from catalogsearch.training.build_indices import (
    build_all_indices,
    build_indices_in_memory,
    load_indices,
)

MAX_PRICE_RE = re.compile(r"\b(?:under|below|less\s+than|max|up\s+to)\s*\$?\s*(\d+(?:,\d{3})*(?:\.\d+)?)", re.I)
BUDGET_CUE_RE = re.compile(r"\b(budget|cheap|cheapest|affordable|inexpensive|low\s*cost|entry[\s-]?level)\b", re.I)
MAC_LAPTOP_ALIAS_RE = re.compile(
    r"\b(mac\s+(?:air|pro|m[1-5])|m[1-5](?:\s+(?:pro|max))?\s+mac)\b",
    re.I,
)

# Order matters: check accessories/peripherals before primary devices
# (e.g. "laptop charger" -> charger, "iphone case" -> accessories, "power bank for laptop" -> power_bank)
CATEGORY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("accessories", re.compile(r"\b(case|cover|strap|stand|keyboard|mouse|sleeve|bag|screen\s+protector)\b", re.I)),
    ("power_bank", re.compile(r"\b(power\s*bank|powerbank|portable\s+battery|external\s+battery)\b", re.I)),
    ("charger", re.compile(r"\b(charger|charging\s+adapter|gan\s+adapter|wall\s+adapter|usb[\s-]?c\s+cable|charging\s+cable)\b", re.I)),
    ("headphones", re.compile(r"\b(headphone|headphones|earbud|earbuds|earphone|earphones|airpods|headset|wh-1000xm\d|wf-1000xm\d|quietcomfort)\b", re.I)),
    ("pc", re.compile(r"\b(desktop|mini\s*pc|gaming\s+pc|workstation|imac|mac\s+mini|mac\s+studio)\b", re.I)),
    ("laptop", re.compile(r"\b(laptop|laptops|notebook|notebooks|macbook|mac\s+(?:air|pro|m[1-5])|m[1-5](?:\s+(?:pro|max))?\s+mac|ultrabook|chromebook|thinkpad|ideapad|zenbook|spectre|xps\s+1[3456])\b", re.I)),
    ("phone", re.compile(r"\b(phone|phones|smartphone|smartphones|iphone|galaxy\s+s\d+|pixel\s+\d+|redmi|oneplus)\b", re.I)),
    ("tablet", re.compile(r"\b(tablet|tablets|ipad)\b", re.I)),
    ("smartwatch", re.compile(r"\b(smartwatch|apple\s+watch|galaxy\s+watch)\b", re.I)),
    ("monitor", re.compile(r"\b(monitor|monitors)\b", re.I)),
    ("printer", re.compile(r"\b(printer|printers)\b", re.I)),
    ("speaker", re.compile(r"\b(speaker|speakers)\b", re.I)),
)


def expand_query_aliases(query: str) -> str:
    """Expand common shorthand terms so lexical retrievers match catalog titles."""
    expanded = str(query or "")
    low = expanded.lower()
    if "window " in f"{low} " and "windows" not in low:
        expanded = f"{expanded} windows"
    if MAC_LAPTOP_ALIAS_RE.search(low) and "macbook" not in low:
        expanded = f"{expanded} macbook"
    return expanded


def extract_query_constraints(query: str) -> dict[str, Any]:
    """Infer target category, explicit max_price, and budget preference from natural queries."""
    text = str(query or "")
    inferred_category: str | None = None
    for cat, pattern in CATEGORY_PATTERNS:
        if pattern.search(text):
            inferred_category = cat
            break

    max_price: float | None = None
    price_match = MAX_PRICE_RE.search(text)
    if price_match:
        try:
            max_price = float(price_match.group(1).replace(",", ""))
        except ValueError:
            max_price = None

    budget_oriented = bool(BUDGET_CUE_RE.search(text))
    return {
        "category": inferred_category,
        "max_price": max_price,
        "budget_oriented": budget_oriented,
    }


def _clean_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(num) or math.isinf(num) else num


def _minmax_normalize(scores: np.ndarray) -> np.ndarray:
    """Scale a 1D score array into [0, 1] safely."""
    if scores.size == 0:
        return scores
    min_val = float(np.min(scores))
    max_val = float(np.max(scores))
    if max_val - min_val <= 1e-12:
        return np.zeros_like(scores, dtype=np.float64)
    return (scores - min_val) / (max_val - min_val)


class ProductRetriever:
    """Unified product retriever supporting tfidf, bm25, dense, and hybrid ranking."""

    def __init__(
        self,
        bundle: dict[str, Any] | None = None,
        indices_dir: Path = config.INDICES_DIR,
    ) -> None:
        self._bundle = bundle
        self.indices_dir = indices_dir
        self._st_model = None

    @classmethod
    def from_products(cls, products: list[dict[str, Any]]) -> "ProductRetriever":
        """Build an in-memory retriever directly from a list of product dicts (great for tests)."""
        return cls(bundle=build_indices_in_memory(products, dense_backend="svd"))

    def _ensure_loaded(self) -> dict[str, Any]:
        if self._bundle is not None:
            return self._bundle
        try:
            self._bundle = load_indices(self.indices_dir)
        except FileNotFoundError:
            build_all_indices(indices_dir=self.indices_dir)
            self._bundle = load_indices(self.indices_dir)
        return self._bundle

    def _tfidf_scores(self, query: str, bundle: dict[str, Any]) -> np.ndarray:
        processed = preprocess_text(query, keep_intent_words=True)
        q_vec = bundle["tfidf_vectorizer"].transform([processed])
        return cosine_similarity(q_vec, bundle["tfidf_matrix"]).ravel()

    def _bm25_scores(self, query: str, bundle: dict[str, Any]) -> np.ndarray:
        tokens = preprocess_tokens(query, keep_intent_words=True)
        if not tokens:
            return np.zeros(len(bundle["products"]), dtype=np.float64)
        return np.asarray(bundle["bm25"].get_scores(tokens), dtype=np.float64)

    def _dense_scores(self, query: str, bundle: dict[str, Any]) -> np.ndarray:
        backend = bundle.get("dense_backend", "svd")
        embeddings = bundle["dense_embeddings"]

        if backend == "sentence_transformers":
            if self._st_model is None:
                from sentence_transformers import SentenceTransformer

                self._st_model = SentenceTransformer(
                    bundle.get("dense_model_name", config.EMBEDDING_MODEL_NAME)
                )
            q_emb = np.asarray(
                self._st_model.encode([query], normalize_embeddings=True),
                dtype=np.float32,
            )
            return (embeddings @ q_emb.T).ravel().astype(np.float64)

        processed = preprocess_text(query, keep_intent_words=True)
        q_tfidf = bundle["tfidf_vectorizer"].transform([processed])
        if backend == "tfidf_dense" or bundle.get("dense_svd") is None:
            q_norm = normalize(q_tfidf.toarray(), norm="l2").astype(np.float32)
        else:
            q_dense = bundle["dense_svd"].transform(q_tfidf)
            q_norm = normalize(q_dense, norm="l2").astype(np.float32)
        return (embeddings @ q_norm.T).ravel().astype(np.float64)

    def _hybrid_scores(self, query: str, bundle: dict[str, Any]) -> np.ndarray:
        """Combine BM25, TF-IDF cosine, and dense scores via weighted fusion + RRF."""
        bm25_raw = self._bm25_scores(query, bundle)
        tfidf_raw = self._tfidf_scores(query, bundle)
        dense_raw = self._dense_scores(query, bundle)

        bm25_norm = _minmax_normalize(bm25_raw)
        tfidf_norm = _minmax_normalize(tfidf_raw)
        dense_norm = _minmax_normalize(dense_raw)
        linear_blend = (
            config.HYBRID_BM25_WEIGHT * bm25_norm
            + config.HYBRID_TFIDF_WEIGHT * tfidf_norm
            + config.HYBRID_DENSE_WEIGHT * dense_norm
        )

        # Reciprocal Rank Fusion over top candidates for robust rank stability
        n = len(bm25_raw)
        rrf = np.zeros(n, dtype=np.float64)
        bm25_order = np.argsort(-bm25_raw)
        tfidf_order = np.argsort(-tfidf_raw)
        dense_order = np.argsort(-dense_raw)
        k = float(config.HYBRID_RRF_K)
        limit = min(n, 100)
        for rank in range(limit):
            rrf[bm25_order[rank]] += 1.0 / (k + rank + 1.0)
            rrf[tfidf_order[rank]] += 1.0 / (k + rank + 1.0)
            rrf[dense_order[rank]] += 0.5 / (k + rank + 1.0)
        rrf_norm = _minmax_normalize(rrf)

        return 0.75 * linear_blend + 0.25 * rrf_norm

    def retrieve(
        self,
        query: str,
        method: str = config.DEFAULT_RETRIEVAL_METHOD,
        top_k: int = config.DEFAULT_TOP_K,
        category: str | None = None,
        max_price: float | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve and rank top_k matching products for query."""
        method_low = method.lower().strip()
        if method_low not in config.RETRIEVAL_METHODS:
            raise ValueError(
                f"Invalid retrieval method '{method}'. Expected one of {config.RETRIEVAL_METHODS}."
            )
        if top_k <= 0 or not str(query or "").strip():
            return []

        bundle = self._ensure_loaded()
        products = bundle["products"]
        search_query = expand_query_aliases(query)

        if method_low == "tfidf":
            scores = self._tfidf_scores(search_query, bundle)
        elif method_low == "bm25":
            scores = self._bm25_scores(search_query, bundle)
        elif method_low == "dense":
            scores = self._dense_scores(search_query, bundle)
        else:
            scores = self._hybrid_scores(search_query, bundle)
            # Soft category boost when the query explicitly names a device type
            # (prevents accessories like phone cases from outranking actual phones in hybrid search)
            if category is None:
                inferred_cat = extract_query_constraints(query)["category"]
                if inferred_cat is not None:
                    cat_bonus = np.array(
                        [0.12 if p.get("category") == inferred_cat else 0.0 for p in products],
                        dtype=np.float64,
                    )
                    scores = scores + cat_bonus

        ranked_indices = np.argsort(-scores)
        results: list[dict[str, Any]] = []
        for idx in ranked_indices:
            product = products[int(idx)]
            if category and product.get("category") != category.lower():
                continue
            price = _clean_float(product.get("price"))
            if max_price is not None:
                if price is None or price > float(max_price):
                    continue
            item = dict(product)
            item["price"] = price
            item["rating"] = _clean_float(product.get("rating"))
            item["score"] = round(float(scores[int(idx)]), 4)
            item["retrieval_method"] = method_low
            results.append(item)
            if len(results) >= top_k:
                break
        return results


_DEFAULT_RETRIEVER: ProductRetriever | None = None


def get_retriever() -> ProductRetriever:
    """Return process-wide singleton ProductRetriever."""
    global _DEFAULT_RETRIEVER
    if _DEFAULT_RETRIEVER is None:
        _DEFAULT_RETRIEVER = ProductRetriever()
    return _DEFAULT_RETRIEVER


def reset_retriever() -> None:
    """Reset cached singleton retriever (useful in tests or after rebuilding indices)."""
    global _DEFAULT_RETRIEVER
    _DEFAULT_RETRIEVER = None


def retrieve(
    query: str,
    method: str = config.DEFAULT_RETRIEVAL_METHOD,
    top_k: int = config.DEFAULT_TOP_K,
) -> list[dict[str, Any]]:
    """Module contract: method in {'tfidf', 'bm25', 'dense', 'hybrid'}."""
    return get_retriever().retrieve(query=query, method=method, top_k=top_k)
