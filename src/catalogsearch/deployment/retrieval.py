"""Classical and dense Information Retrieval: TF-IDF cosine, BM25, Dense, and Hybrid."""

from __future__ import annotations

from functools import cached_property, lru_cache
import math
import os
from pathlib import Path
import re
from typing import Any

import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import DamerauLevenshtein
from scipy.stats import rankdata
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

from catalogsearch import config
from catalogsearch.preprocessing.clean_products import BRAND_PATTERNS
from catalogsearch.preprocessing.text_pipeline import TOKEN_RE, correct_query_typos, lexical_query_tokens
from catalogsearch.training.build_indices import (
    build_all_indices,
    build_indices_in_memory,
    embedding_model,
    load_indices,
    semantic_passage,
)

AMOUNT = r"\s*\$?\s*(\d+(?:,\d{3})*(?:\.\d+)?)\s*\$?(?!\w|[,.]\d)"
MAX_PRICE_RE = re.compile(
    r"\b(under|below|less\s+than|max(?:imum)?|up\s+to|within|budget\s+(?:of|is))" + AMOUNT
    + r"|(?:\$\s*(\d+(?:,\d{3})*(?:\.\d+)?)|(\d+(?:,\d{3})*(?:\.\d+)?)\s*\$)\s+(?:budget|limit|or\s+less)\b",
    re.I,
)
MIN_PRICE_RE = re.compile(r"\b(over|above|more\s+than|at\s+least|min(?:imum)?)" + AMOUNT, re.I)
AROUND_PRICE_RE = re.compile(
    r"\b(?:around|about|roughly|approx(?:imately)?|near)\s+(?:\$\s*(\d+(?:,\d{3})*(?:\.\d+)?)|(\d+(?:,\d{3})*(?:\.\d+)?)\s*\$)(?!\w|[,.]\d)",
    re.I,
)
RANGE_RE = re.compile(r"\bbetween" + AMOUNT + r"\s+and" + AMOUNT, re.I)
BUDGET_CUE_RE = re.compile(r"\b(budget|cheap|cheapest|affordable|inexpensive|low\s*cost|low\s*price|entry[\s-]?level|economical)\b", re.I)
MAC_LAPTOP_ALIAS_RE = re.compile(
    r"\b(mac\s+(?:air|pro|m[1-5])|m[1-5](?:\s+(?:pro|max))?\s+mac)\b",
    re.I,
)
_CLAUSE_BOUNDARY_RE = re.compile(r"\b(?:for|with|from|that|which|to)\b", re.I)
_CASTING_CUE_RE = re.compile(r"\b(?:cast|casting|screen\s*mirror(?:ing)?|mirror(?:ing)?)\b", re.I)

# Order matters: check accessories/peripherals before primary devices
# (e.g. "laptop charger" -> charger, "iphone case" -> accessories, "power bank for laptop" -> power_bank)
CATEGORY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("accessories", re.compile(r"\b(cases?|covers?|straps?|stands?|cables?|keyboards?|mouse|sleeves?|bags?|screen\s+protectors?)\b", re.I)),
    ("power_bank", re.compile(r"\b(power\s*banks?|powerbanks?|portable\s+(?:batter(?:y|ies)|chargers?)|external\s+batter(?:y|ies)|backup\s+batter(?:y|ies)|battery\s+packs?)\b", re.I)),
    ("charger", re.compile(r"\b(chargers?|charging\s+(?:adapters?|bricks?|pads?|docks?|stations?)|power\s+bricks?|gan\s+adapters?|wall\s+adapters?|usb[\s-]?c\s+cables?|charging\s+cables?)\b", re.I)),
    ("headphones", re.compile(r"\b(headphones?|earbuds?|earphones?|air\s*pods?|galaxy\s+buds\d*|headsets?|wh-?1000xm\d|wf-?1000xm\d|quietcomfort|tws)\b", re.I)),
    ("laptop", re.compile(r"\b(laptops?|notebooks?|macbooks?|mac\s+(?:air|pro|m[1-5])|m[1-5](?:\s+(?:pro|max))?\s+mac|ultrabooks?|chromebooks?|thinkpads?|ideapads?|zenbooks?|vivobooks?|spectre|xps\s+1[3456])\b", re.I)),
    ("pc", re.compile(r"\b(pcs?|desktops?|mini\s*pcs?|gaming\s+pcs?|workstations?|imacs?|mac\s+mini|mac\s+studio|computers?)\b", re.I)),
    ("phone", re.compile(r"\b(phones?|smartphones?|cell[\s-]?phones?|mobile\s+phones?|handphones?|iphones?|galaxy\s+s\d+|galaxy\s+a\d+|galaxy\s+z\s*(?:fold|flip)|pixel\s+\d+|redmi|oneplus)\b", re.I)),
    ("tv", re.compile(r"\b(tvs?|televisions?|hdtvs?|smart\s+tvs?|bravia)\b", re.I)),
    ("tablet", re.compile(r"\b(tablets?|ipads?|galaxy\s+tab)\b", re.I)),
    ("smartwatch", re.compile(r"\b(smartwatch(?:es)?|smart\s+watch(?:es)?|fitness\s+(?:watch(?:es)?|trackers?)|apple\s+watch(?:es)?|galaxy\s+watch(?:es)?)\b", re.I)),
    ("monitor", re.compile(r"\b(monitors?|external\s+displays?|computer\s+screens?)\b", re.I)),
    ("printer", re.compile(r"\b(printers?|scanners?|ecotank|laserjet)\b", re.I)),
    ("speaker", re.compile(r"\b(speakers?|soundbars?|boombox|partybox)\b", re.I)),
)


# Unambiguous product-family -> (canonical brand, primary category, family key, title filter regex).
# Enforces brand + series filtering on queries like "which airpod has best battery life"
# without interfering with compatibility clauses (e.g. "case for airpods" or "power bank for iphone").
PRODUCT_FAMILY_RULES: tuple[tuple[str, str, str, re.Pattern[str], re.Pattern[str]], ...] = (
    ("Apple", "headphones", "airpods", re.compile(r"\bair\s*pods?\b", re.I), re.compile(r"\bair\s*pods?\b", re.I)),
    ("Apple", "phone", "iphone", re.compile(r"\biphones?\b", re.I), re.compile(r"\biphone\b", re.I)),
    ("Apple", "tablet", "ipad", re.compile(r"\bipads?\b", re.I), re.compile(r"\bipad\b", re.I)),
    ("Apple", "laptop", "macbook", re.compile(r"\bmacbooks?\b", re.I), re.compile(r"\bmacbook\b", re.I)),
    ("Apple", "smartwatch", "apple_watch", re.compile(r"\bapple\s+watch(?:es)?\b", re.I), re.compile(r"\bapple\s+watch\b|\bwatch\s+(?:ultra|series|se)\b", re.I)),
    ("Samsung", "headphones", "galaxy_buds", re.compile(r"\bgalaxy\s+buds?\d*\b", re.I), re.compile(r"\bgalaxy\s+buds?\d*\b", re.I)),
    ("Samsung", "tablet", "galaxy_tab", re.compile(r"\bgalaxy\s+tab\b", re.I), re.compile(r"\bgalaxy\s+tab\b", re.I)),
    ("Samsung", "smartwatch", "galaxy_watch", re.compile(r"\bgalaxy\s+(?:watch|fit)\b", re.I), re.compile(r"\bgalaxy\s+(?:watch|fit)\b", re.I)),
    ("Samsung", "phone", "galaxy", re.compile(r"\bgalaxy(?:\s+(?:s|a|z|m|note|fold|flip)\w*)?\b", re.I), re.compile(r"\bgalaxy\b", re.I)),
    ("Google", "phone", "pixel", re.compile(r"\bpixels?(?:\s+\d+\w*)?\b", re.I), re.compile(r"\bpixel\b", re.I)),
    ("Lenovo", "laptop", "thinkpad", re.compile(r"\bthinkpads?\b", re.I), re.compile(r"\bthinkpad\b", re.I)),
    ("Lenovo", "laptop", "ideapad", re.compile(r"\bideapads?\b", re.I), re.compile(r"\bideapad\b", re.I)),
    ("ASUS", "laptop", "zenbook", re.compile(r"\bzenbooks?\b", re.I), re.compile(r"\bzenbook\b", re.I)),
    ("ASUS", "laptop", "vivobook", re.compile(r"\bvivobooks?\b", re.I), re.compile(r"\bvivobook\b", re.I)),
    ("Bose", "headphones", "quietcomfort", re.compile(r"\bquietcomfort\b|\bqc\d{2}\b", re.I), re.compile(r"\bquietcomfort\b|\bqc\d{2}\b", re.I)),
    ("Sony", "tv", "bravia", re.compile(r"\bbravia\b", re.I), re.compile(r"\bbravia\b", re.I)),
)
_PRODUCT_FAMILY_TITLE_RE: dict[str, re.Pattern[str]] = {
    fam_key: title_re for _, _, fam_key, _, title_re in PRODUCT_FAMILY_RULES
}


def _match_category(text: str) -> str | None:
    return next((cat for cat, pattern in CATEGORY_PATTERNS if pattern.search(text)), None)


def _extract_primary_category_brand_and_family(text: str) -> tuple[str | None, str | None, str | None]:
    """Identify the primary requested device category, brand, and product family before secondary clauses."""
    segments = [seg.strip() for seg in _CLAUSE_BOUNDARY_RE.split(text) if seg.strip()]
    cat_seg_idx: int | None = None
    category: str | None = None
    for idx, seg in enumerate(segments):
        found = _match_category(seg)
        if found is not None:
            cat_seg_idx = idx
            category = found
            break
    if category is None:
        category = _match_category(text)

    if category is None or category in {"accessories", "charger", "power_bank"} or cat_seg_idx is None:
        brand_text = text
    else:
        # For primary devices (e.g. "budget TV that can cast from Apple laptop"), keep brands
        # in the primary clause or brand-only clauses, but ignore brands tied to a different device.
        brand_segments = list(segments[: cat_seg_idx + 1])
        for seg in segments[cat_seg_idx + 1 :]:
            seg_cat = _match_category(seg)
            if seg_cat is None or seg_cat == category:
                brand_segments.append(seg)
        brand_text = " ".join(brand_segments)

    matched_brands: list[str] = []
    for name, pattern in BRAND_PATTERNS:
        if pattern.search(brand_text) and name not in matched_brands:
            matched_brands.append(name)

    matched_families: list[tuple[str, str]] = []  # (brand, family_key)
    for fam_brand, fam_cat, fam_key, query_re, _ in PRODUCT_FAMILY_RULES:
        if not query_re.search(brand_text):
            continue
        # Never narrow accessories/chargers/power_banks to a primary device family ("case for airpods")
        if category in {"accessories", "charger", "power_bank"}:
            if fam_brand not in matched_brands:
                matched_brands.append(fam_brand)
            continue
        if category is None or category == fam_cat:
            if not any(fk == fam_key for _, fk in matched_families):
                matched_families.append((fam_brand, fam_key))
            if fam_brand not in matched_brands:
                matched_brands.append(fam_brand)

    # Multi-brand comparison queries (e.g. "iphone vs samsung" or "airpods and galaxy buds")
    # must not be collapsed onto a single brand/family filter when called without arm splitting.
    if len(matched_brands) >= 2 and re.search(r"\b(?:vs\.?|versus|or|and)\b", brand_text, re.I):
        return category, None, None

    brand = matched_brands[0] if matched_brands else None
    product_family = matched_families[0][1] if len(matched_families) == 1 else None
    return category, brand, product_family


def _extract_primary_category_and_brand(text: str) -> tuple[str | None, str | None]:
    """Backwards-compatible wrapper returning (category, brand)."""
    category, brand, _ = _extract_primary_category_brand_and_family(text)
    return category, brand


def expand_query_aliases(query: str) -> str:
    """Expand common shopper shorthand and everyday synonyms so lexical retrievers match catalog titles."""
    expanded = str(query or "")
    # Normalize singular 'airpod' / 'air pod' -> 'airpods' and 'galaxy bud' -> 'galaxy buds'
    expanded = re.sub(r"\bair\s*pods?\b", "airpods", expanded, flags=re.I)
    expanded = re.sub(r"\bgalaxy\s+bud\b", "galaxy buds", expanded, flags=re.I)
    low = expanded.lower()
    if "window " in f"{low} " and "windows" not in low:
        expanded = f"{expanded} windows"
    if re.search(r"\ball[ -]in[ -]one\b", low) and "aio" not in low:
        expanded = f"{expanded} all-in-one aio"
    if MAC_LAPTOP_ALIAS_RE.search(low) and "macbook" not in low:
        expanded = f"{expanded} macbook"
    if _CASTING_CUE_RE.search(low):
        primary_cat, _ = _extract_primary_category_and_brand(expanded)
        if primary_cat in {"tv", "monitor"}:
            extras = [term for term in ("chromecast", "smartcast", "airplay", "screen mirroring") if term not in low]
            if extras:
                expanded = f"{expanded} {' '.join(extras)}"
    # Everyday phrasing -> catalog technical terms (additive so original catalog spellings keep matching)
    if re.search(r"\b(?:sweat[\s-]?proof|splash[\s-]?proof|swim(?:ming)?|shower|rain)\b", low):
        if "waterproof" not in low and "ipx" not in low:
            expanded = f"{expanded} waterproof ipx7 ipx4"
    if re.search(r"\b(?:block\s+noise|quiet\s+for\s+flights?|airplane|commut(?:e|ing)|noise\s+reduction)\b", low) and "anc" not in low:
        expanded = f"{expanded} anc noise cancelling"
    if re.search(r"\b(?:power\s+brick|wall\s+brick|charging\s+brick)\b", low) and "charger" not in low:
        expanded = f"{expanded} charger adapter"
    if re.search(r"\b(?:backup\s+battery|external\s+battery|portable\s+charger)\b", low) and "power bank" not in low:
        expanded = f"{expanded} power bank"
    if re.search(r"\b(?:photography|good\s+photos?|selfie|vlogging)\b", low) and "camera" not in low:
        expanded = f"{expanded} camera"
    return expanded


def extract_query_constraints(query: str) -> dict[str, Any]:
    """Extract comparable USD bounds and catalog identity constraints."""
    text = str(query or "")
    category, brand, product_family = _extract_primary_category_brand_and_family(text)
    lower, upper = MIN_PRICE_RE.search(text), MAX_PRICE_RE.search(text)
    around = AROUND_PRICE_RE.search(text)
    interval = RANGE_RE.search(text)

    def amount(value: str) -> float:
        return float(value.replace(",", ""))

    min_price = amount(lower[2]) if lower else None
    max_price = amount(upper[2] or upper[3] or upper[4]) if upper else None
    if interval:
        min_price, max_price = amount(interval[1]), amount(interval[2])
    elif around and min_price is None and max_price is None:
        center = amount(around[1] or around[2])
        min_price = round(center * 0.70, 2)
        max_price = round(center * 1.30, 2)
    return {
        "category": category, "brand": brand, "product_family": product_family,
        "max_price": max_price, "min_price": min_price,
        "exclusive_max": bool(upper and upper[1] and upper[1].lower() in {"under", "below", "less than"}),
        "exclusive_min": bool(lower and lower[1].lower() in {"over", "above", "more than"}),
        "budget_oriented": bool(BUDGET_CUE_RE.search(text)),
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


@lru_cache(maxsize=1)
def cross_encoder():
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    threads = max(1, int(os.getenv("ONNX_THREADS", "2")))
    return TextCrossEncoder("Xenova/ms-marco-MiniLM-L-6-v2", threads=threads)


def _dense_enabled(bundle: dict[str, Any]) -> bool:
    """True when dense embeddings are loaded and allowed (set IR_DENSE=0 for 512 MB hosts)."""
    if bundle.get("dense_embeddings") is None or bundle.get("dense_backend") == "disabled":
        return False
    if bundle.get("dense_backend") == "fastembed" and os.getenv("IR_DENSE", "1") == "0":
        return False
    return True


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
        self._terms: set[str] = set()
        self._canonical_codes: dict[str, str] = {}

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

    def _correct_query(self, text: str, bundle: dict[str, Any]) -> str:
        if not self._terms:
            self._terms = {t for t in bundle["tfidf_vectorizer"].vocabulary_ if " " not in t}
            self._canonical_codes = {t.replace("-", ""): t for t in sorted(self._terms) if "-" in t and (
                t == "usb-c" or (any(c.isdigit() for c in t) and any(c.isalpha() for c in t))
            )}
        return TOKEN_RE.sub(lambda m: self._correct_token(m[0].lower()), text)

    def _correct_token(self, token: str) -> str:
        if token in self._canonical_codes:
            return self._canonical_codes[token]
        if len(token) < 4 or token in self._terms:
            return token
        # Match phonetic spellings such as "ifone" to "iphone". Restrict short
        # corrections to product families and brands to avoid incidental terms.
        identity = [name.lower() for name, _ in BRAND_PATTERNS] + [
            "iphone", "airpods", "headphones", "earbuds", "laptop", "desktop", "charger", "earphones",
        ]
        for name in identity:
            if token == name.replace("ph", "f"):
                return name
        choices = sorted(self._terms) if any(c.isdigit() for c in token) else identity
        match = process.extractOne(token, choices, scorer=DamerauLevenshtein.distance, score_cutoff=1)
        return match[0] if match else token

    def _tfidf_scores(self, query: str, bundle: dict[str, Any]) -> np.ndarray:
        processed = " ".join(lexical_query_tokens(query))
        q_vec = bundle["tfidf_vectorizer"].transform([processed])
        return cosine_similarity(q_vec, bundle["tfidf_matrix"]).ravel()

    def _bm25_scores(self, query: str, bundle: dict[str, Any]) -> np.ndarray:
        tokens = lexical_query_tokens(query)
        if not tokens:
            return np.zeros(len(bundle["products"]), dtype=np.float64)
        return np.asarray(bundle["bm25"].get_scores(tokens), dtype=np.float64)

    def _dense_scores(self, query: str, bundle: dict[str, Any]) -> np.ndarray:
        if not _dense_enabled(bundle):
            # Low-memory fallback (IR_DENSE=0): stay lexical without loading ONNX into RAM.
            return self._tfidf_scores(query, bundle)

        backend = bundle.get("dense_backend", "svd")
        embeddings = bundle["dense_embeddings"]

        if backend == "fastembed":
            encoder = embedding_model(bundle["dense_model_name"])
            vector = next(encoder.query_embed(query))
            return embeddings @ normalize(vector.reshape(1, -1))[0]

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

        processed = " ".join(lexical_query_tokens(query))
        q_tfidf = bundle["tfidf_vectorizer"].transform([processed])
        if backend == "tfidf_dense" or bundle.get("dense_svd") is None:
            q_norm = normalize(q_tfidf.toarray(), norm="l2").astype(np.float32)
        else:
            q_dense = bundle["dense_svd"].transform(q_tfidf)
            q_norm = normalize(q_dense, norm="l2").astype(np.float32)
        return (embeddings @ q_norm.T).ravel().astype(np.float64)

    @cached_property
    def _title_terms(self) -> list[frozenset[str]]:
        """Normalize title and manufacturer the same way as the query."""
        return [
            frozenset(lexical_query_tokens(f"{p['title']} {p['brand']}"))
            for p in self._ensure_loaded()["products"]
        ]

    def _title_coverage(self, query: str) -> np.ndarray:
        terms = set(lexical_query_tokens(query))
        return np.fromiter(
            (len(terms & title) / max(1, len(terms)) for title in self._title_terms),
            dtype=float, count=len(self._title_terms),
        )

    def _hybrid_scores(self, query: str, bundle: dict[str, Any]) -> np.ndarray:
        """Combine BM25, TF-IDF cosine, and dense scores via weighted fusion + RRF."""
        bm25_raw = self._bm25_scores(query, bundle)
        tfidf_raw = self._tfidf_scores(query, bundle)
        use_dense = _dense_enabled(bundle)

        bm25_norm = _minmax_normalize(bm25_raw)
        tfidf_norm = _minmax_normalize(tfidf_raw)
        if use_dense:
            dense_raw = self._dense_scores(query, bundle)
            dense_norm = _minmax_normalize(dense_raw)
            linear_blend = (
                config.HYBRID_BM25_WEIGHT * bm25_norm
                + config.HYBRID_TFIDF_WEIGHT * tfidf_norm
                + config.HYBRID_DENSE_WEIGHT * dense_norm
            )
            rrf_inputs: tuple[tuple[np.ndarray, float], ...] = (
                (bm25_raw, 1.0),
                (tfidf_raw, 1.0),
                (dense_raw, 0.5),
            )
        else:
            lex_total = max(config.HYBRID_BM25_WEIGHT + config.HYBRID_TFIDF_WEIGHT, 1e-9)
            linear_blend = (
                (config.HYBRID_BM25_WEIGHT / lex_total) * bm25_norm
                + (config.HYBRID_TFIDF_WEIGHT / lex_total) * tfidf_norm
            )
            rrf_inputs = ((bm25_raw, 1.0), (tfidf_raw, 1.0))

        # Reciprocal Rank Fusion over top candidates for robust rank stability
        n = len(bm25_raw)
        rrf = np.zeros(n, dtype=np.float64)
        limit = min(n, 100)
        for raw, weight in rrf_inputs:
            # Equal evidence must get equal ranks, even for identical products at different prices.
            ranks = rankdata(-raw, method="average")
            selected = (ranks <= limit) & (raw > 0)
            rrf[selected] += weight / (config.HYBRID_RRF_K + ranks[selected])
        rrf_norm = _minmax_normalize(rrf)

        # Reward listings whose identity fields cover the full request. This
        # distinguishes an exact model/spec from a mention in compatibility copy.
        return 0.55 * linear_blend + 0.20 * rrf_norm + 0.25 * self._title_coverage(query)

    @staticmethod
    def _eligible_products(
        products: list[dict[str, Any]], query: str, constraints: dict[str, Any],
        category: str | None, min_price: float | None, max_price: float | None,
        brand: str | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Keep category and price bounds strict; relax inferred brand or accessory subtype on empty results."""
        explicit_category = category
        category = (category or constraints["category"] or "").lower()
        requested_brand = (brand or constraints["brand"] or "").casefold()
        lower = max(v for v in (min_price, constraints["min_price"], -math.inf) if v is not None)
        upper = min(v for v in (max_price, constraints["max_price"], math.inf) if v is not None)
        prices = np.array([_clean_float(p.get("price")) for p in products], dtype=float)
        eligible = np.ones(len(products), dtype=bool)
        if lower != -math.inf:
            eligible &= prices >= lower
        if upper != math.inf:
            eligible &= prices <= upper
        if constraints["exclusive_min"]:
            eligible &= prices > constraints["min_price"]
        if constraints["exclusive_max"]:
            eligible &= prices < constraints["max_price"]

        accessory_query = constraints["category"] == "accessories"
        categories = np.array([p.get("category", "other") for p in products])
        category_mask = categories == category
        if category == "accessories" and accessory_query and re.search(r"\bcables?\b", query, re.I) and explicit_category is None:
            # Some sources file charging cables alongside wall chargers.
            category_mask |= np.array([
                p.get("category") == "charger" and "cable" in p["title"].lower()
                for p in products
            ])
        if category:
            eligible &= category_mask

        if accessory_query and category == "accessories":
            accessory_term = CATEGORY_PATTERNS[0][1].search(query)
            if accessory_term:
                subtype = accessory_term[0].lower().rstrip("s")
                subtype_matches = np.array([subtype in p["title"].lower() for p in products])
                if np.any(eligible & subtype_matches):
                    eligible &= subtype_matches

        component_brand = category in {"laptop", "pc"} and requested_brand in {"intel", "amd", "nvidia"}
        if requested_brand and (brand or not component_brand):
            matches = np.array([str(p.get("brand", "")).casefold() == requested_brand for p in products])
            if not brand:
                # An inferred brand can be present only in a title (compatibility or missing metadata).
                if not np.any(eligible & matches) or accessory_query or category in {"charger", "power_bank"}:
                    pattern = re.compile(r"\b" + re.escape(requested_brand) + r"\b", re.I)
                    matches |= np.array([bool(pattern.search(p["title"])) for p in products])
            if brand or np.any(eligible & matches):
                eligible &= matches

        requested_family = constraints.get("product_family")
        if requested_family and requested_family in _PRODUCT_FAMILY_TITLE_RE and not brand:
            fam_re = _PRODUCT_FAMILY_TITLE_RE[requested_family]
            fam_matches = np.array([bool(fam_re.search(str(p.get("title") or ""))) for p in products])
            if np.any(eligible & fam_matches):
                eligible &= fam_matches

        return eligible, prices

    @staticmethod
    def _rerank_candidates(
        query: str, products: list[dict[str, Any]], candidates: np.ndarray, scores: np.ndarray,
    ) -> None:
        """Rescore the first 20 eligible hits in their original score interval."""
        if len(candidates) < 2:
            return
        shortlist = candidates[np.argsort(-scores[candidates], kind="stable")[:20]]
        passages = [semantic_passage(products[i]) for i in shortlist]
        logits = list(cross_encoder().rerank(query, passages))
        first_stage = scores[shortlist]
        blended = (_minmax_normalize(first_stage) + _minmax_normalize(np.array(logits))) / 2
        scores[shortlist] = first_stage.min() + np.maximum(np.ptp(first_stage), 1e-8) * blended

    def retrieve(
        self,
        query: str,
        method: str = config.DEFAULT_RETRIEVAL_METHOD,
        top_k: int = config.DEFAULT_TOP_K,
        category: str | None = None,
        max_price: float | None = None,
        min_price: float | None = None,
        brand: str | None = None,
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
        typo_fixed, _ = correct_query_typos(query)
        search_query = expand_query_aliases(typo_fixed)

        constraints = extract_query_constraints(typo_fixed)
        corrected = self._correct_query(search_query, bundle)
        inferred = extract_query_constraints(corrected)
        for field in ("category", "brand", "product_family"):
            constraints[field] = constraints[field] or inferred[field]
        constraints["budget_oriented"] = constraints["budget_oriented"] or inferred["budget_oriented"]
        # Price expressions are filters, not product attributes to match in titles.
        ranking_query = corrected
        for pattern in (RANGE_RE, MAX_PRICE_RE, MIN_PRICE_RE, AROUND_PRICE_RE):
            ranking_query = pattern.sub(" ", ranking_query)
        scorer = {
            "tfidf": self._tfidf_scores, "bm25": self._bm25_scores,
            "dense": self._dense_scores, "hybrid": self._hybrid_scores,
        }[method_low]
        scores = scorer(ranking_query, bundle)
        eligible, prices = self._eligible_products(products, corrected, constraints, category, min_price, max_price, brand)
        if not (category or constraints["category"]):
            accessories = np.array([p["category"] == "accessories" for p in products])
            scores = scores - accessories * (0.2 * np.ptp(scores))

        if constraints["budget_oriented"]:
            priced = eligible & np.isfinite(prices)
            if np.any(priced):
                scores = _minmax_normalize(scores)
                scores[priced] += 0.25 * (1 - _minmax_normalize(prices[priced]))
        else:
            # Gently demote discontinued / decade-old Amazon listings (e.g. 2006 wired Bose QC3)
            # unless the user explicitly asked for that model code or generation.
            q_low = corrected.lower()
            is_quality_query = bool(
                re.search(
                    r"\b(?:best\s+sound(?:\s+quality)?|sound\s+quality|best\s+audio|"
                    r"best\s+noise\s+cancel(?:l?ing|lation)|better\s+noise\s+cancel(?:l?ing|lation)|"
                    r"flagship|highest\s+quality|top\s+rated)\b",
                    q_low,
                )
            )
            wants_wired = bool(re.search(r"\bwired\b", q_low))
            wants_waterproof = bool(re.search(r"\b(?:waterproof|water[\s-]?resistant|sweat[\s-]?proof|splash[\s-]?proof|swim|rain|ipx?\d)\b", q_low))
            wants_anc = bool(re.search(r"\b(?:anc|noise[\s-]?cancel|noise\s+reduction|quiet)\b", q_low))
            wants_battery = bool(re.search(r"\b(?:battery|playtime|long[\s-]?lasting|all[\s-]?day)\b", q_low))
            wants_fast_charge = bool(re.search(r"\b(?:fast\s+charg|quick\s+charg|gan|pd\b|power\s+delivery)\b", q_low))
            wants_gaming = bool(re.search(r"\b(?:gaming|esports|fps|120hz|144hz|rtx)\b", q_low))
            wants_heavy_compute = bool(re.search(r"\b(?:coding|programming|developer|video\s+editing|3d|rendering|photoshop|workstation)\b", q_low))
            for idx in np.flatnonzero(eligible):
                prod = products[int(idx)]
                title_low = str(prod.get("title") or "").lower()
                specs = prod.get("specs") or {}
                is_legacy = "discontinued by manufacturer" in title_low
                if not is_legacy and isinstance(specs, dict):
                    dfa = str(specs.get("Date First Available") or "")
                    yr_m = re.search(r"\b(19\d{2}|20\d{2})\b", dfa)
                    if yr_m and int(yr_m.group(1)) <= 2015:
                        is_legacy = True
                if is_legacy:
                    # Do not penalize if the user specifically named this model's number/code
                    model_num = str(specs.get("Item model number") or "").lower() if isinstance(specs, dict) else ""
                    specific_hit = (model_num and len(model_num) >= 4 and model_num in q_low) or bool(
                        re.search(r"\b(?:quietcomfort\s*3|qc\s*3|sie2i|mdr-?[a-z0-9]+)\b", q_low)
                    )
                    if not specific_hit:
                        scores[int(idx)] -= 0.22

                if isinstance(specs, dict):
                    if wants_waterproof and "Water Resistance" in specs:
                        scores[int(idx)] += 0.06
                    if wants_anc and "Noise Cancellation" in specs:
                        scores[int(idx)] += 0.06
                    if wants_battery and ("Battery Life" in specs or "Battery" in specs or "Capacity" in specs):
                        scores[int(idx)] += 0.04
                    if wants_fast_charge and ("Output Power" in specs or "Fast Charging" in specs or "Technology" in specs):
                        scores[int(idx)] += 0.05
                    if wants_gaming and ("Graphics" in specs or "Refresh Rate" in specs):
                        scores[int(idx)] += 0.06
                    if wants_heavy_compute and prod.get("category") in {"laptop", "pc"}:
                        ram_val = str(specs.get("RAM") or "")
                        ram_m = re.search(r"(\d+)", ram_val)
                        if ram_m and int(ram_m.group(1)) >= 16:
                            scores[int(idx)] += 0.06

                if is_quality_query:
                    p_price = prices[int(idx)]
                    # On "best sound quality" / "best noise cancelling", prefer flagship wireless/ANC
                    # models over $7-$18 budget wired earphones unless the user asked for wired/budget.
                    if not wants_wired and "wired" in title_low and np.isfinite(p_price) and p_price < 25.0:
                        scores[int(idx)] -= 0.12
                    if isinstance(specs, dict) and (
                        "Noise Cancellation" in specs or "Audio Tech" in specs or "Driver Size" in specs
                    ):
                        scores[int(idx)] += 0.05
                    if np.isfinite(p_price) and p_price >= 100.0 and prod.get("category") in {"headphones", "speaker"}:
                        scores[int(idx)] += 0.05

        candidates = np.flatnonzero(eligible)
        if method_low == "hybrid" and bundle["dense_backend"] == "fastembed" and os.getenv("IR_RERANK", "1") == "1":
            self._rerank_candidates(ranking_query, products, candidates, scores)
        ranked_indices = candidates[np.argsort(-scores[candidates], kind="stable")][:top_k]
        results: list[dict[str, Any]] = []
        for idx in ranked_indices:
            product = products[int(idx)]
            price = _clean_float(product.get("price"))
            item = dict(product)
            item["price"] = price
            item["rating"] = _clean_float(product.get("rating"))
            raw_score = float(scores[int(idx)])
            clamped_score = min(1.0, max(0.0, raw_score)) if method_low in {"hybrid", "tfidf", "dense"} else max(0.0, raw_score)
            item["score"] = round(clamped_score, 4)
            item["retrieval_method"] = method_low
            results.append(item)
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
