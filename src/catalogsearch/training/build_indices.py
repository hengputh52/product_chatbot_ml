"""Build and persist TF-IDF, BM25, and dense retrieval indices over cleaned products."""

from __future__ import annotations

import argparse
from functools import lru_cache
import json
import math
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
    OUTLIER_TITLE, build_search_text, catalog_category, load_clean_products,
)
from catalogsearch.preprocessing.text_pipeline import TOKEN_RE

ONNX_MODEL = "BAAI/bge-small-en-v1.5"


@lru_cache(maxsize=1)
def embedding_model(name: str):
    from fastembed import TextEmbedding

    return TextEmbedding(model_name=name, threads=4)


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


def _search_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the serving view, in precisely the row order used by all three indices."""
    return [
        dict(record, category=catalog_category(record["category"], record["title"]))
        for record in records if not record.get("catalog_outlier")
    ]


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

    products = _search_records(catalog_records)
    if not products:
        raise ValueError("Cannot index an empty consumer catalog.")

    docs = [build_search_text(p) or "empty" for p in products]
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
        json.dumps(bundle["catalog_records"], ensure_ascii=False),
        encoding="utf-8",
    )
    return indices_dir


def load_indices(indices_dir: Path = config.INDICES_DIR) -> dict[str, Any]:
    """Load persisted TF-IDF, BM25, dense indices, and product metadata."""
    required = [
        indices_dir / "tfidf_index.joblib",
        indices_dir / "bm25_index.joblib",
        indices_dir / "dense_index.joblib",
        indices_dir / "catalog_records.json",
    ]
    missing = [p for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing index files in {indices_dir}: {[p.name for p in missing]}. "
            "Run `python -m catalogsearch.training.build_indices` first."
        )

    tfidf_obj = joblib.load(indices_dir / "tfidf_index.joblib")
    bm25 = joblib.load(indices_dir / "bm25_index.joblib")
    dense_obj = joblib.load(indices_dir / "dense_index.joblib")
    products = json.loads((indices_dir / "catalog_records.json").read_text(encoding="utf-8"))

    return {
        "products": _search_records(products),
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
