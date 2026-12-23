"""Build and persist TF-IDF, BM25, and dense retrieval indices over cleaned products."""

from __future__ import annotations

import argparse
from functools import lru_cache
import gc
import json
import math
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from catalogsearch import config
from catalogsearch.preprocessing.clean_products import (
    OUTLIER_TITLE,
    build_search_text,
    catalog_category,
    extract_structured_specs_and_features,
    load_catalog_enrichment,
    load_clean_products,
    synthesize_overview,
)
from catalogsearch.preprocessing.text_pipeline import TOKEN_RE

ONNX_MODEL = "BAAI/bge-small-en-v1.5"


@lru_cache(maxsize=1)
def embedding_model(name: str):
    from fastembed import TextEmbedding

    threads = max(1, int(os.getenv("ONNX_THREADS", "2")))
    return TextEmbedding(model_name=name, threads=threads)


def semantic_passage(product: dict[str, Any]) -> str:
    """Encode product identity and salient attributes once, using natural text."""
    # Lead with the listing name. Shipping, supplier and promotional copy in
    # scraped descriptions can otherwise dominate the embedding for short queries.
    fields = [product["title"], product.get("category"), product.get("brand")]
    fields.extend((product.get("features") or [])[:3])
    return ". ".join(str(field) for field in fields if field)[:450]


def _build_dense_index(
    texts: list[str],
    tfidf_matrix: Any,
    backend: str = "auto",
    svd_components: int = config.DENSE_SVD_COMPONENTS,
) -> dict[str, Any]:
    """Encode passages with the same model family that will encode queries."""
    if backend in {"auto", "fastembed"}:
        vectors = embedding_model(ONNX_MODEL).passage_embed(texts, batch_size=16)
        return {
            "backend": "fastembed", "model_name": ONNX_MODEL,
            "embeddings": normalize(np.stack(list(vectors))).astype(np.float32),
            "svd": None,
        }

    if backend == "sentence_transformers":
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(config.EMBEDDING_MODEL_NAME)
        embeddings = np.asarray(
            model.encode(texts, show_progress_bar=False, normalize_embeddings=True),
            dtype=np.float32,
        )
        return {
            "backend": "sentence_transformers",
            "model_name": config.EMBEDDING_MODEL_NAME,
            "embeddings": embeddings,
            "svd": None,
        }

    # For tiny corpora (e.g. unit tests), keep lossless L2-normalized dense TF-IDF vectors
    n_docs, n_terms = tfidf_matrix.shape
    if n_docs <= svd_components or n_terms <= 2:
        embeddings = normalize(tfidf_matrix.toarray(), norm="l2").astype(np.float32)
        return {
            "backend": "tfidf_dense",
            "model_name": f"tfidf-dense-{n_terms}",
            "embeddings": embeddings,
            "svd": None,
        }

    # Fast, deterministic latent semantic (LSA) dense vectors over TF-IDF
    max_comp = min(svd_components, n_docs - 1, n_terms - 1)
    max_comp = max(2, max_comp)
    svd = TruncatedSVD(n_components=max_comp, random_state=config.RANDOM_STATE)
    raw_dense = svd.fit_transform(tfidf_matrix)
    embeddings = normalize(raw_dense, norm="l2").astype(np.float32)
    return {
        "backend": "svd",
        "model_name": f"tfidf-svd-{max_comp}",
        "embeddings": embeddings,
        "svd": svd,
    }


def _search_records(
    records: list[dict[str, Any]],
    *,
    enrich: bool = True,
    synthesize_overviews: bool = False,
) -> list[dict[str, Any]]:
    """Return the serving view, in precisely the row order used by all three indices."""
    enrichment_map = load_catalog_enrichment() if enrich else {}
    serving: list[dict[str, Any]] = []
    for record in records:
        if record.get("catalog_outlier"):
            continue
        item = dict(record)
        item["category"] = catalog_category(item["category"], item["title"])
        for field in ("price", "rating"):
            val = item.get(field)
            if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
                item[field] = None
        if not isinstance(item.get("specs"), dict):
            item["specs"] = {}
        if enrich:
            enriched_specs, enriched_features = extract_structured_specs_and_features(item)
            item["specs"] = enriched_specs
            item["features"] = enriched_features
            if synthesize_overviews:
                override = enrichment_map.get(str(item.get("product_id") or ""))
                if isinstance(override, dict) and override.get("overview"):
                    item["description"] = str(override["overview"]).strip()
                else:
                    item["description"] = synthesize_overview(item, enriched_specs, enriched_features)
        serving.append(item)
    return serving


def build_indices_in_memory(
    products: list[dict[str, Any]],
    dense_backend: str = "fastembed",
    svd_components: int = config.DENSE_SVD_COMPONENTS,
) -> dict[str, Any]:
    """Build TF-IDF, BM25, and dense retrieval artifacts in memory."""
    # Keep all source IDs and categories available to catalog consumers.
    catalog_records = [
        {
            "product_id": p["product_id"],
            "title": p.get("title", ""),
            "brand": p.get("brand", "Unknown"),
            "category": p.get("category", "other"),
            "catalog_outlier": bool(p.get("catalog_outlier") or OUTLIER_TITLE.search(p["title"])),
            **({"raw_category": p["raw_category"]} if p.get("raw_category") else {}),
            "price": p.get("price"),
            "rating": p.get("rating"),
            "source": p.get("source", ""),
            "description": p.get("description") or "",
            "features": p.get("features") or [],
            "specs": p.get("specs") or {},
            "image_url": p.get("image_url", ""),
            "source_url": p.get("source_url", ""),
        }
        for p in products
    ]

    for record in catalog_records:
        for field in ("price", "rating"):
            if record[field] is not None and not math.isfinite(float(record[field])):
                record[field] = None

    # Build lexical BM25/TF-IDF over raw cleaned records (no duplicated synthetic spec tokens),
    # then enrich serving records with structured specs & features for LLM analysis, UI, and dense passages.
    raw_serving = _search_records(catalog_records, enrich=False)
    if not raw_serving:
        raise ValueError("Cannot index an empty consumer catalog.")

    docs = [build_search_text(p) or "empty" for p in raw_serving]
    products = _search_records(catalog_records, enrich=True)
    tokenized_docs = [doc.split() for doc in docs]
    tfidf_vectorizer = TfidfVectorizer(
        token_pattern=TOKEN_RE.pattern,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    tfidf_matrix = tfidf_vectorizer.fit_transform(docs)
    bm25 = BM25Okapi(tokenized_docs)
    dense = _build_dense_index(
        [semantic_passage(p) for p in products],
        tfidf_matrix=tfidf_matrix,
        backend=dense_backend,
        svd_components=svd_components,
    )

    return {
        "catalog_records": catalog_records,
        "products": products,
        "tfidf_vectorizer": tfidf_vectorizer,
        "tfidf_matrix": tfidf_matrix,
        "bm25": bm25,
        "dense_backend": dense["backend"],
        "dense_model_name": dense["model_name"],
        "dense_embeddings": dense["embeddings"],
        "dense_svd": dense["svd"],
    }


def build_all_indices(
    products_path: Path = config.CLEAN_PRODUCTS_PATH,
    indices_dir: Path = config.INDICES_DIR,
    dense_backend: str = "fastembed",
) -> Path:
    """Build and persist TF-IDF, BM25, and dense indices to data/processed/indices/."""
    config.ensure_directories()
    if products_path.suffix == ".json":
        products = json.loads(products_path.read_text(encoding="utf-8"))
    elif (products_path == config.CLEAN_PRODUCTS_PATH and not products_path.exists()
          and not config.RAW_PRODUCTS_PATH.exists() and not config.RAW_PRODUCTS_CSV_PATH.exists()):
        # Source checkouts ship catalog records; raw/clean exports may be private.
        products = json.loads((config.INDICES_DIR / "catalog_records.json").read_text(encoding="utf-8"))
    else:
        products = load_clean_products(products_path, auto_clean=products_path == config.CLEAN_PRODUCTS_PATH)
    bundle = build_indices_in_memory(products, dense_backend=dense_backend)

    # Persist enriched specs, features, and clean sentence-complete Overviews (~620 chars)
    # into catalog_records.json AFTER extracting from full descriptions so Render 512 MB RAM
    # stays low without losing any battery/chip/hardware specs!
    enrichment_map = load_catalog_enrichment()
    persisted_records: list[dict[str, Any]] = []
    for rec in bundle["catalog_records"]:
        saved = dict(rec)
        if not saved.get("catalog_outlier"):
            serving_cat = catalog_category(saved["category"], saved["title"])
            probe = {**saved, "category": serving_cat}
            enriched_specs, enriched_features = extract_structured_specs_and_features(probe)
            saved["specs"] = enriched_specs
            saved["features"] = enriched_features
            override = enrichment_map.get(str(saved.get("product_id") or ""))
            if isinstance(override, dict) and override.get("overview"):
                saved["description"] = str(override["overview"]).strip()
            else:
                saved["description"] = synthesize_overview(probe, enriched_specs, enriched_features)
        persisted_records.append(saved)

    indices_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"vectorizer": bundle["tfidf_vectorizer"], "matrix": bundle["tfidf_matrix"]},
        indices_dir / "tfidf_index.joblib",
    )
    joblib.dump(bundle["bm25"], indices_dir / "bm25_index.joblib")
    joblib.dump(
        {
            "backend": bundle["dense_backend"],
            "model_name": bundle["dense_model_name"],
            "embeddings": bundle["dense_embeddings"],
            "svd": bundle["dense_svd"],
        },
        indices_dir / "dense_index.joblib",
    )
    (indices_dir / "catalog_records.json").write_text(
        json.dumps(persisted_records, ensure_ascii=False),
        encoding="utf-8",
    )
    return indices_dir


def load_indices(
    indices_dir: Path = config.INDICES_DIR,
    *,
    load_dense: bool | None = None,
) -> dict[str, Any]:
    """Load persisted TF-IDF, BM25, dense indices, and product metadata."""
    use_dense = (os.getenv("IR_DENSE", "1") != "0") if load_dense is None else load_dense
    required = [
        indices_dir / "tfidf_index.joblib",
        indices_dir / "bm25_index.joblib",
        indices_dir / "catalog_records.json",
    ]
    if use_dense:
        required.append(indices_dir / "dense_index.joblib")
    missing = [p for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing index files in {indices_dir}: {[p.name for p in missing]}. "
            "Run `python -m catalogsearch.training.build_indices` first."
        )

    tfidf_obj = joblib.load(indices_dir / "tfidf_index.joblib")
    bm25 = joblib.load(indices_dir / "bm25_index.joblib")
    if use_dense:
        dense_obj = joblib.load(indices_dir / "dense_index.joblib")
    else:
        dense_obj = {"backend": "disabled", "model_name": "disabled", "embeddings": None, "svd": None}

    # Stream JSON directly from file handle instead of reading the whole string into memory first
    with (indices_dir / "catalog_records.json").open("r", encoding="utf-8") as fh:
        raw_products = json.load(fh)
    serving_products = _search_records(raw_products)
    del raw_products
    gc.collect()

    return {
        "products": serving_products,
        "tfidf_vectorizer": tfidf_obj["vectorizer"],
        "tfidf_matrix": tfidf_obj["matrix"],
        "bm25": bm25,
        "dense_backend": dense_obj["backend"],
        "dense_model_name": dense_obj["model_name"],
        "dense_embeddings": dense_obj["embeddings"],
        "dense_svd": dense_obj["svd"],
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for building all search indices."""
    parser = argparse.ArgumentParser(description="Build TF-IDF, BM25, and dense search indices.")
    parser.add_argument("--products", type=Path, default=config.CLEAN_PRODUCTS_PATH)
    parser.add_argument("--output-dir", type=Path, default=config.INDICES_DIR)
    parser.add_argument(
        "--dense-backend",
        choices=["fastembed", "svd", "sentence_transformers"],
        default="fastembed",
        help="Dense representation backend (default: ONNX BGE small).",
    )
    args = parser.parse_args(argv)

    out_dir = build_all_indices(
        products_path=args.products,
        indices_dir=args.output_dir,
        dense_backend=args.dense_backend,
    )
    bundle = load_indices(out_dir)
    print(
        f"Built indices for {len(bundle['products']):,} products in {out_dir} "
        f"(tfidf={bundle['tfidf_matrix'].shape}, dense={bundle['dense_embeddings'].shape}, "
        f"backend={bundle['dense_backend']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
