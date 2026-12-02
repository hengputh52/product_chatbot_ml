"""Build and persist TF-IDF, BM25, and dense retrieval indices over cleaned products."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from catalogsearch import config
from catalogsearch.preprocessing.clean_products import load_clean_products, run_cleaning_pipeline
from catalogsearch.preprocessing.text_pipeline import preprocess_tokens


def _build_dense_index(
    texts: list[str],
    tfidf_matrix: Any,
    backend: str = "auto",
    svd_components: int = config.DENSE_SVD_COMPONENTS,
) -> dict[str, Any]:
    """Create dense document vectors using sentence-transformers or normalized TruncatedSVD."""
    use_st = False
    if backend == "sentence_transformers":
        use_st = True
    elif backend == "auto":
        try:
            import sentence_transformers  # noqa: F401

            use_st = False  # default to fast local SVD unless explicitly requested for offline determinism
        except ImportError:
            use_st = False

    if use_st:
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


def build_indices_in_memory(
    products: list[dict[str, Any]],
    dense_backend: str = "svd",
    svd_components: int = config.DENSE_SVD_COMPONENTS,
) -> dict[str, Any]:
    """Build TF-IDF, BM25, and dense retrieval artifacts in memory."""
    if not products:
        raise ValueError("Cannot build retrieval indices on an empty product list.")

    docs = [
        p.get("search_text")
        or f"{p.get('title', '')} {p.get('brand', '')} {p.get('category', '')} {p.get('description', '')}"
        for p in products
    ]
    tokenized_docs = [preprocess_tokens(doc, keep_intent_words=True) or ["empty"] for doc in docs]

    tfidf_vectorizer = TfidfVectorizer(
        max_features=config.INDEX_TFIDF_MAX_FEATURES,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    tfidf_matrix = tfidf_vectorizer.fit_transform(docs)
    bm25 = BM25Okapi(tokenized_docs)
    dense = _build_dense_index(
        docs,
        tfidf_matrix=tfidf_matrix,
        backend=dense_backend,
        svd_components=svd_components,
    )

    # Keep lightweight product payload aligned with matrix row indices
    catalog_records = [
        {
            "product_id": p["product_id"],
            "title": p.get("title", ""),
            "brand": p.get("brand", "Unknown"),
            "category": p.get("category", "other"),
            "price": p.get("price"),
            "rating": p.get("rating"),
            "source": p.get("source", ""),
            "description": (p.get("description") or "")[:400],
            "specs": p.get("specs") or {},
            "image_url": p.get("image_url", ""),
            "source_url": p.get("source_url", ""),
        }
        for p in products
    ]

    return {
        "products": catalog_records,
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
    dense_backend: str = "svd",
) -> Path:
    """Build and persist TF-IDF, BM25, and dense indices to data/processed/indices/."""
    config.ensure_directories()
    if not products_path.exists():
        run_cleaning_pipeline(output_jsonl=products_path)

    products = load_clean_products(products_path, auto_clean=True)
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
        json.dumps(bundle["products"], ensure_ascii=False),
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
        "products": products,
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
        choices=["svd", "sentence_transformers"],
        default="svd",
        help="Dense representation backend (default: fast offline TF-IDF+SVD).",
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
