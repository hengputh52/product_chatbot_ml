"""Fast query-product Learning-to-Rank (LTR) feature extractor for Model 2.

Designed to stay 100% lexical + structured interaction (zero dense ONNX or pandas
dependency at inference time) so training and serving behave identically both
locally and on 512 MB Render instances (`IR_DENSE=0`).

Every feature in `LTR_FEATURE_NAMES` is orthogonal and monotonically aligned with
product relevance (higher value -> stronger relevance signal).
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
from scipy.stats import rankdata

from catalogsearch import config
from catalogsearch.deployment.retrieval import (
    MAX_PRICE_RE,
    MIN_PRICE_RE,
    RANGE_RE,
    _clean_float,
    _minmax_normalize,
    expand_query_aliases,
    extract_query_constraints,
)
from catalogsearch.preprocessing.text_pipeline import (
    SCREEN_SIZE_RE,
    correct_query_typos,
    lexical_query_tokens,
    normalize_text,
    tokenize,
)

LTR_FEATURE_NAMES: tuple[str, ...] = (
    "bm25_log",
    "tfidf_cosine",
    "hybrid_lexical_score",
    "bm25_ratio_to_top",
    "tfidf_ratio_to_top",
    "title_coverage",
    "body_token_overlap",
    "exact_brand_match",
    "exact_category_match",
    "price_constraint_satisfied",
    "spec_model_match",
    "rating_norm",
)

_APPLE_CHIP_RE = re.compile(r"\b(m[1-5])(?:\s+(pro|max|ultra))?\b", re.IGNORECASE)
_EXCLUSIVE_TIER_WORDS: tuple[str, ...] = ("pro", "max", "ultra", "plus", "mini", "air", "lite", "fe")
_GENERIC_UNIT_RE = re.compile(
    r"^\d+(?:gb|tb|mb|kb|w|kw|wh|mah|hz|khz|mhz|ghz|mm|cm|m|ft|lb|lbs|oz|db|nits?|fps|rpm|ppi|"
    r"v|a|ah|mp|nm|k|g|h|hr|hrs|ms|x|px|p|in|inch|inches|st|nd|rd|th)?$"
)
_GENERIC_ALNUM: frozenset[str] = frozenset(
    {
        "2in1", "3in1", "4in1", "5in1", "ddr3", "ddr4", "ddr5", "usb2", "usb3", "usb4",
        "hdmi2", "wifi5", "wifi6", "wifi6e", "wifi7", "bt5", "win10", "win11", "4k", "8k", "2k", "5g", "4g",
    }
)
# Product-line tokens that unambiguously imply a brand even when the brand word itself is omitted.
_IMPLIED_BRAND_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Apple", re.compile(r"\b(?:macbook|iphone|ipad|airpods|imac|mac\s+(?:mini|studio|air|pro))\b", re.IGNORECASE)),
    ("Samsung", re.compile(r"\bgalaxy\b", re.IGNORECASE)),
    ("Google", re.compile(r"\bpixel\b", re.IGNORECASE)),
    ("Lenovo", re.compile(r"\b(?:thinkpad|ideapad)\b", re.IGNORECASE)),
    ("Dell", re.compile(r"\b(?:xps|inspiron|latitude|alienware)\b", re.IGNORECASE)),
    ("ASUS", re.compile(r"\b(?:zenbook|vivobook|rog\s+strix|rog\s+zephyrus)\b", re.IGNORECASE)),
    ("Bose", re.compile(r"\bquietcomfort\b", re.IGNORECASE)),
    ("Sony", re.compile(r"\b(?:wh|wf)-?1000xm\d|bravia\b", re.IGNORECASE)),
    ("Xiaomi", re.compile(r"\bredmi\b", re.IGNORECASE)),
)


def _infer_query_brand(query: str, explicit_brand: str | None) -> str | None:
    if explicit_brand:
        return explicit_brand
    for brand, pattern in _IMPLIED_BRAND_PATTERNS:
        if pattern.search(query):
            return brand
    return None


def _is_specific_model_token(token: str) -> bool:
    squashed = token.replace("-", "").lower()
    if (
        len(squashed) < 2
        or _GENERIC_UNIT_RE.match(squashed)
        or re.match(r"^\d+x\d+$", squashed)
        or squashed in _GENERIC_ALNUM
    ):
        return False
    return any(c.isdigit() for c in squashed) and any(c.isalpha() for c in squashed)


def _title_has_screen_size(title_low: str, size: str) -> bool:
    escaped = re.escape(size)
    return bool(
        re.search(
            rf"(?:\b{escaped}\s*(?:''|\"|-?inch(?:es)?\b|-?in\b|-m[1-5]\b)|\b(?:pro|air|xps|laptop|tv|monitor)\s+{escaped}\b)",
            title_low,
        )
    )


def _spec_model_alignment(ranking_query: str, title: str) -> float:
    """Return hardware/model/screen-size alignment score in [-1.0, 1.0]; 0.0 when not applicable."""
    q_low = ranking_query.lower()
    t_low = str(title or "").lower()
    t_squashed = re.sub(r"[^a-z0-9]+", "", t_low)
    t_tokens = set(tokenize(normalize_text(t_low)))
    q_tokens = tokenize(normalize_text(q_low))

    checks: list[float] = []

    size_match = SCREEN_SIZE_RE.search(q_low)
    if size_match:
        req_size = size_match.group(1)
        if _title_has_screen_size(t_low, req_size):
            checks.append(1.0)
        elif SCREEN_SIZE_RE.search(t_low):
            checks.append(-1.0)
        else:
            checks.append(-0.5)

    chip_match = _APPLE_CHIP_RE.search(q_low)
    if chip_match:
        gen = chip_match.group(1).lower()
        tier = (chip_match.group(2) or "").lower()
        gen_re = re.compile(rf"(?:\b|\d-){re.escape(gen)}\b", re.IGNORECASE)
        if gen_re.search(t_low):
            if tier:
                tier_re = re.compile(rf"(?:\b|\d-){re.escape(gen)}\s+{re.escape(tier)}\b", re.IGNORECASE)
                checks.append(1.0 if tier_re.search(t_low) else -0.5)
            else:
                checks.append(1.0)
        elif _APPLE_CHIP_RE.search(t_low):
            checks.append(-1.0)
        else:
            checks.append(-0.5)

    model_tokens = [tok for tok in q_tokens if _is_specific_model_token(tok)]
    if model_tokens:
        hits = sum(
            1
            for tok in model_tokens
            if (tok in t_tokens) or (tok.replace("-", "") in t_squashed)
        )
        checks.append(2.0 * (hits / len(model_tokens)) - 1.0)

    gen_nums = [
        tok
        for tok in q_tokens
        if tok.isdigit() and 1 <= len(tok) <= 2 and int(tok) <= 30
    ]
    if gen_nums and not size_match:
        hits = sum(1 for num in gen_nums if re.search(rf"\b{re.escape(num)}\b", t_low))
        checks.append(2.0 * (hits / len(gen_nums)) - 1.0)

    requested_tiers = [w for w in _EXCLUSIVE_TIER_WORDS if w in q_tokens]
    if requested_tiers:
        hits = sum(1 for w in requested_tiers if w in t_tokens)
        checks.append(2.0 * (hits / len(requested_tiers)) - 1.0)

    if not checks:
        return 0.0
    return float(np.clip(np.mean(checks), -1.0, 1.0))


def _brand_match_score(requested_brand: str | None, product: dict[str, Any]) -> float:
    """Monotonic brand compatibility in [0.0, 1.0]: 1.0 exact, 0.5 unspecified, 0.0 mismatch."""
    if not requested_brand:
        return 0.5
    req = requested_brand.casefold()
    prod_brand = str(product.get("brand") or "").strip().casefold()
    if prod_brand == req:
        return 1.0
    title = str(product.get("title") or "")
    if re.search(r"\b" + re.escape(req) + r"\b", title, re.IGNORECASE):
        return 0.9
    if req == "apple" and re.search(r"\b(?:macbook|iphone|ipad|airpods|imac)\b", title, re.IGNORECASE):
        return 0.95
    if req == "samsung" and re.search(r"\bgalaxy\b", title, re.IGNORECASE):
        return 0.95
    return 0.0


def _category_match_score(requested_category: str | None, query: str, product: dict[str, Any]) -> float:
    """Monotonic category compatibility in [0.0, 1.0]: 1.0 match or unspecified, 0.0 mismatch."""
    if not requested_category:
        return 1.0
    req = requested_category.lower()
    prod_cat = str(product.get("category") or "other").lower()
    if prod_cat == req:
        return 1.0
    if (
        req == "accessories"
        and prod_cat == "charger"
        and "cable" in query.lower()
        and "cable" in str(product.get("title") or "").lower()
    ):
        return 0.9
    return 0.0


def _price_match_score(constraints: dict[str, Any], product: dict[str, Any]) -> float:
    """Monotonic price compatibility in [0.0, 1.0]: 1.0 satisfied, 0.5 no bound, 0.0 violated."""
    min_price = constraints.get("min_price")
    max_price = constraints.get("max_price")
    if min_price is None and max_price is None:
        return 0.5
    price = _clean_float(product.get("price"))
    if price is None:
        return 0.25
    if min_price is not None:
        if constraints.get("exclusive_min"):
            if not (price > min_price):
                return 0.0
        elif not (price >= min_price):
            return 0.0
    if max_price is not None:
        if constraints.get("exclusive_max"):
            if not (price < max_price):
                return 0.0
        elif not (price <= max_price):
            return 0.0
    return 1.0


def _lexical_rrf_norm(bm25_raw: np.ndarray, tfidf_raw: np.ndarray) -> np.ndarray:
    n = len(bm25_raw)
    rrf = np.zeros(n, dtype=np.float64)
    limit = min(n, 100)
    for raw in (bm25_raw, tfidf_raw):
        ranks = rankdata(-raw, method="average")
        selected = (ranks <= limit) & (raw > 0)
        rrf[selected] += 1.0 / (config.HYBRID_RRF_K + ranks[selected])
    return _minmax_normalize(rrf)


def prepare_query_lexical_context(
    query: str,
    retriever: Any,
    bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute catalog-wide lexical scores once per query for fast candidate feature lookup."""
    active_bundle = bundle if bundle is not None else retriever._ensure_loaded()
    products = active_bundle["products"]

    pid_to_idx = active_bundle.get("_pid_to_idx")
    if pid_to_idx is None or len(pid_to_idx) != len(products):
        pid_to_idx = {str(p.get("product_id")): i for i, p in enumerate(products)}
        active_bundle["_pid_to_idx"] = pid_to_idx

    typo_fixed, _ = correct_query_typos(query)
    search_query = expand_query_aliases(typo_fixed)
    constraints = extract_query_constraints(typo_fixed)
    corrected = retriever._correct_query(search_query, active_bundle)
    inferred = extract_query_constraints(corrected)
    for field in ("category", "brand"):
        constraints[field] = constraints[field] or inferred[field]
    constraints["brand"] = _infer_query_brand(corrected, constraints.get("brand"))
    constraints["budget_oriented"] = constraints["budget_oriented"] or inferred["budget_oriented"]

    ranking_query = corrected
    for pattern in (RANGE_RE, MAX_PRICE_RE, MIN_PRICE_RE):
        ranking_query = pattern.sub(" ", ranking_query)
    ranking_query = " ".join(ranking_query.split())

    bm25_raw = np.maximum(retriever._bm25_scores(ranking_query, active_bundle), 0.0)
    tfidf_raw = np.maximum(retriever._tfidf_scores(ranking_query, active_bundle), 0.0)
    bm25_norm = _minmax_normalize(bm25_raw)
    tfidf_norm = _minmax_normalize(tfidf_raw)
    rrf_norm = _lexical_rrf_norm(bm25_raw, tfidf_raw)
    title_cov = retriever._title_coverage(ranking_query)

    lex_total = max(config.HYBRID_BM25_WEIGHT + config.HYBRID_TFIDF_WEIGHT, 1e-9)
    linear_blend = (
        (config.HYBRID_BM25_WEIGHT / lex_total) * bm25_norm
        + (config.HYBRID_TFIDF_WEIGHT / lex_total) * tfidf_norm
    )
    hybrid_lexical = 0.55 * linear_blend + 0.20 * rrf_norm + 0.25 * title_cov

    return {
        "ranking_query": ranking_query,
        "corrected_query": corrected,
        "constraints": constraints,
        "query_tokens": set(lexical_query_tokens(ranking_query)),
        "pid_to_idx": pid_to_idx,
        "bm25_raw": bm25_raw,
        "tfidf_raw": tfidf_raw,
        "title_cov": title_cov,
        "hybrid_lexical": hybrid_lexical,
    }


def extract_ltr_features(
    query: str,
    candidates: list[dict[str, Any]],
    retriever: Any,
    *,
    bundle: dict[str, Any] | None = None,
    query_ctx: dict[str, Any] | None = None,
) -> np.ndarray:
    """Return an (n_candidates, 12) float32 feature matrix aligned with `LTR_FEATURE_NAMES`."""
    n = len(candidates)
    if n == 0:
        return np.zeros((0, len(LTR_FEATURE_NAMES)), dtype=np.float32)

    ctx = query_ctx if query_ctx is not None else prepare_query_lexical_context(query, retriever, bundle=bundle)
    pid_to_idx: dict[str, int] = ctx["pid_to_idx"]
    q_tokens: set[str] = ctx["query_tokens"]
    constraints: dict[str, Any] = ctx["constraints"]
    ranking_query: str = ctx["ranking_query"]
    corrected_query: str = ctx["corrected_query"]

    bm25_vals = np.zeros(n, dtype=np.float64)
    tfidf_vals = np.zeros(n, dtype=np.float64)
    hybrid_lex_vals = np.zeros(n, dtype=np.float64)
    title_cov_vals = np.zeros(n, dtype=np.float64)

    for row, prod in enumerate(candidates):
        pid = str(prod.get("product_id") or "")
        idx = pid_to_idx.get(pid)
        if idx is not None:
            bm25_vals[row] = float(ctx["bm25_raw"][idx])
            tfidf_vals[row] = float(ctx["tfidf_raw"][idx])
            hybrid_lex_vals[row] = float(ctx["hybrid_lexical"][idx])
            title_cov_vals[row] = float(ctx["title_cov"][idx])
        else:
            fallback_score = _clean_float(prod.get("score")) or 0.0
            hybrid_lex_vals[row] = fallback_score
            title_tokens = set(lexical_query_tokens(f"{prod.get('title', '')} {prod.get('brand', '')}"))
            title_cov_vals[row] = len(q_tokens & title_tokens) / max(1, len(q_tokens)) if q_tokens else 0.0

    top_bm25 = float(np.max(bm25_vals)) if n else 0.0
    top_tfidf = float(np.max(tfidf_vals)) if n else 0.0
    bm25_ratio = bm25_vals / top_bm25 if top_bm25 > 1e-9 else np.zeros(n, dtype=np.float64)
    tfidf_ratio = tfidf_vals / top_tfidf if top_tfidf > 1e-9 else np.zeros(n, dtype=np.float64)

    out = np.zeros((n, len(LTR_FEATURE_NAMES)), dtype=np.float32)
    req_brand = constraints.get("brand")
    req_cat = constraints.get("category")

    for row, prod in enumerate(candidates):
        title = str(prod.get("title") or "")
        brand = str(prod.get("brand") or "")
        category = str(prod.get("category") or "")
        desc = str(prod.get("description") or "")[:300]

        if q_tokens:
            body_tokens = set(lexical_query_tokens(f"{title} {brand} {category} {desc}"))
            body_overlap = len(q_tokens & body_tokens) / len(q_tokens)
        else:
            body_overlap = 0.0

        rating = _clean_float(prod.get("rating"))
        rating_norm = float(np.clip(rating / 5.0, 0.0, 1.0)) if rating is not None else 0.7

        out[row, 0] = math.log1p(max(0.0, bm25_vals[row]))
        out[row, 1] = tfidf_vals[row]
        out[row, 2] = hybrid_lex_vals[row]
        out[row, 3] = bm25_ratio[row]
        out[row, 4] = tfidf_ratio[row]
        out[row, 5] = title_cov_vals[row]
        out[row, 6] = body_overlap
        out[row, 7] = _brand_match_score(req_brand, prod)
        out[row, 8] = _category_match_score(req_cat, corrected_query, prod)
        out[row, 9] = _price_match_score(constraints, prod)
        out[row, 10] = _spec_model_alignment(ranking_query, title)
        out[row, 11] = rating_norm

    return out
