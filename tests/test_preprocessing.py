"""Unit tests for text preprocessing, product cleaning, and classifier features."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from catalogsearch.deployment.retrieval import ProductRetriever, expand_query_aliases, extract_query_constraints
from catalogsearch.training.build_indices import build_all_indices, build_indices_in_memory, load_indices

from catalogsearch.preprocessing.clean_products import (
    clean_product_record,
    clean_products_dataframe,
    normalize_category,
    parse_price,
)
from catalogsearch.preprocessing.features import (
    QueryMetaFeatureExtractor,
    build_feature_pipeline,
    split_intent_dataset,
)
from catalogsearch.preprocessing.text_pipeline import (
    normalize_text,
    preprocess_text,
    preprocess_tokens,
    remove_stopwords,
    tokenize,
)


def test_text_pipeline_preserves_model_codes_and_intent_words():
    assert normalize_text("Sony WH-1000XM5 | $299") == "sony wh-1000xm5 299 usd"
    assert "wh-1000xm5" in tokenize("sony wh-1000xm5")

    info_clean = preprocess_text("Which laptop is best for programming under $1,000?")
    assert "which" in info_clean
    assert "best" in info_clean
    assert "under" in info_clean
    assert "1000" in info_clean

    # Removing intent words drops question words when keep_intent_words=False
    stripped = remove_stopwords(["which", "laptop", "is", "best"], keep_intent_words=False)
    assert stripped == ["laptop"]


def test_preprocess_tokens_handles_empty_or_none():
    assert preprocess_tokens("") == []
    assert preprocess_text(None) == ""  # type: ignore[arg-type]


def test_parse_price_and_category_normalization():
    assert parse_price("$1,299.50") == 1299.50
    assert parse_price(49.99) == 49.99
    assert parse_price(None) is None
    assert parse_price(0.0) is None
    assert parse_price(1_000_000.0) is None

    assert normalize_category("smartphone") == "phone"
    assert normalize_category("powerbank") == "power_bank"
    assert normalize_category("earbuds") == "headphones"
    assert normalize_category("wireless-charger") == "charger"
    assert normalize_category("apple", title="Apple MacBook Pro 14 M3") == "laptop"
    assert normalize_category("gaming", title="Dell Alienware m16 R2 Gaming Laptop") == "laptop"


def test_clean_product_record_infers_brand_and_deduplicates():
    raw = [
        {
            "product_id": "test:1",
            "title": "Sony WH-1000XM5 Wireless ANC Headphones",
            "description": "Flagship noise cancelling headphones.",
            "brand": "",
            "category": "headphones",
            "price": "$279.00",
            "specs": {"Battery": "30h"},
            "features": ["ANC", "Bluetooth 5.2"],
            "rating": 4.8,
            "source": "unit_test",
        },
        {
            "product_id": "test:1",
            "title": "Duplicate",
            "description": "",
            "brand": "",
            "category": "headphones",
            "price": 279,
            "source": "unit_test",
        },
    ]
    rec = clean_product_record(raw[0])
    assert rec["brand"] == "Sony"
    assert rec["price"] == 279.0
    assert rec["category"] == "headphones"
    assert rec["in_target_category"] is True
    assert "wh-1000xm5" in rec["search_text"]

    df = clean_products_dataframe(raw)
    assert len(df) == 1


def test_meta_feature_extractor_and_feature_union():
    queries = [
        "sony wh-1000xm5",
        "which laptop is best for programming under $1000?",
    ]
    meta = QueryMetaFeatureExtractor().transform(queries)
    assert meta.shape == (2, len(QueryMetaFeatureExtractor.FEATURE_NAMES))
    # Second query has question mark and starts with question word
    assert meta[0, 2] == 0.0
    assert meta[1, 2] == 1.0
    assert meta[1, 3] == 1.0

    union = build_feature_pipeline(use_embeddings=False)
    X = union.fit_transform(queries)
    assert X.shape[0] == 2
    assert X.shape[1] > len(QueryMetaFeatureExtractor.FEATURE_NAMES)


def test_split_intent_dataset_stratifies():
    df = pd.DataFrame(
        {
            "query": [f"phone model {i}" for i in range(10)] + [f"how does phone {i} work?" for i in range(10)],
            "label": ["search"] * 10 + ["info"] * 10,
        }
    )
    X_tr, X_te, y_tr, y_te = split_intent_dataset(df, test_size=0.2, random_state=42)
    assert len(X_tr) == 16
    assert len(X_te) == 4
    assert set(y_te.unique()) == {"search", "info"}


@pytest.fixture(scope="module")
def search_catalog():
    rows = [
        ("phone", "Apple iPhone 15 Pro Max", "phone", 650),
        ("case", "Protective Case for Apple iPhone 15 Pro Max", "smartphone", 8),
        ("sony", "Sony WH-1000XM5", "headphones", 299),
        ("cheap", "Acer Notebook", "laptop", 350),
        ("edge", "Dell Laptop", "laptop", 500),
        ("unknown", "Dell Laptop no price", "laptop", None),
        ("expensive", "Dell Laptop premium", "laptop", 1450),
        ("desktop", "Dell workstation", "computer", 450),
        ("cable", "USB-C 3-in-1 cable", "accessories", 12),
        ("ev", "60kW EV Charging Station", "charger", 4834),
        ("router", "VPN Router Cisco RV325", "accessories", 200),
    ]
    products = [clean_product_record(dict(product_id=id_, title=title, category=cat, price=price))
                for id_, title, cat, price in rows]
    products[0].update(features=["Face ID"], description="screen " * 140)
    return build_indices_in_memory(products, dense_backend="svd")


def test_index_contains_model_codes_metadata_and_only_consumer_items(search_catalog):
    words = search_catalog["tfidf_vectorizer"].vocabulary_
    assert {"wh-1000xm5", "wh1000xm5", "usb-c", "usbc", "3-in-1", "3in1"} <= words.keys()
    assert "for" not in words
    records = {p["product_id"]: p for p in search_catalog["products"]}
    assert not {"router", "ev"}.intersection(records)
    flagged = {p["product_id"] for p in search_catalog["catalog_records"] if p["catalog_outlier"]}
    assert flagged == {"router", "ev"}
    assert records["phone"]["features"] == ["Face ID"]
    assert len(records["phone"]["description"]) == 980


@pytest.mark.parametrize("method", ["tfidf", "bm25", "dense", "hybrid"])
def test_constraints_accessories_and_typos(search_catalog, method):
    retriever = ProductRetriever(bundle=search_catalog)

    def ids(query, **filters):
        return [p["product_id"] for p in retriever.retrieve(query, method=method, **filters)]

    assert ids("iphone 15 pro max") == ["phone"]
    assert ids("ifone 15 pro") == ["phone"]
    assert ids("soni wh1000xm5") == ["sony"]
    assert ids("case for iphone 15 pro") == ["case"]
    assert ids("laptop under 500") == ["cheap"]
    assert set(ids("best laptop under $1,000")) == {"cheap", "edge"}
    assert ids("Dell notebook between $350 and $500") == ["edge"]
    assert ids("cheap pc under 500") == ["desktop"]
    assert ids("laptop under $20") == []
    assert ids("laptop", min_price=600, brand="Dell") == ["expensive"]
    assert ids("Asus laptop under $500") == ["cheap"]  # relax inferred brand only


def test_price_bounds_do_not_consume_model_storage():
    assert extract_query_constraints("iPhone 15 Pro Max 256GB")["max_price"] is None
    assert extract_query_constraints("PC under $1,099.99")["max_price"] == 1099.99


def test_budget_breaks_ties_and_never_exceeds_explicit_limit():
    retriever = ProductRetriever.from_products([
        dict(product_id=str(price), title="Student laptop", category="laptop", price=price)
        for price in (400, 350, 550)
    ])
    hits = retriever.retrieve("cheap laptop under 500")
    assert [hit["price"] for hit in hits] == [350, 400]


def test_full_catalog_and_search_rows_stay_aligned_after_reload(tmp_path):
    records = [
        {"product_id": "bundled", "category": "headphones", "title": "Galaxy Buds (Free Case)"},
        {"product_id": "ev", "category": "charger", "title": "EV Charging Station"},
        {"product_id": "case", "category": "phone", "title": "Clear case for iPhone"},
        {"product_id": "buds", "category": "headphones", "title": "Earbuds with Charging Case"},
    ]
    source = tmp_path / "products.json"
    source.write_text(json.dumps(records))
    directory = build_all_indices(source, tmp_path / "indices", dense_backend="svd")
    catalog = json.loads((directory / "catalog_records.json").read_text())
    assert [row["category"] for row in catalog] == [row["category"] for row in records]
    assert [row["product_id"] for row in catalog if row["catalog_outlier"]] == ["ev"]

    bundle = load_indices(directory)
    assert [(p["product_id"], p["category"]) for p in bundle["products"]] == [
        ("bundled", "headphones"), ("case", "accessories"), ("buds", "headphones"),
    ]
    assert bundle["tfidf_matrix"].shape[0] == bundle["dense_embeddings"].shape[0] == 3
    assert ProductRetriever(bundle).retrieve("clear case", method="tfidf")[0]["product_id"] == "case"


def test_component_brand_and_mac_aliases_preserve_device_matches():
    retriever = ProductRetriever.from_products([
        dict(product_id="nuc", title="ASUS NUC mini PC Intel i7", brand="ASUS", category="pc"),
        dict(product_id="apple", title="Apple MacBook Air", brand="Apple", category="laptop"),
        dict(product_id="intel", title="Intel desktop workstation", brand="Intel", category="pc"),
    ])
    assert "nuc" in {p["product_id"] for p in retriever.retrieve("Intel NUC mini PC")}
    assert retriever.retrieve("mac air")[0]["product_id"] == "apple"
    assert extract_query_constraints("mac mini m2")["category"] == "pc"
    assert "windows" in expand_query_aliases("budget window laptop")
    assert extract_query_constraints("portable charger battery pack")["category"] == "power_bank"


def test_tv_category_cleaning_and_multi_device_constraints():
    from catalogsearch.preprocessing.clean_products import catalog_category

    # Non-TV noise and TV accessories inside the raw `tv` category are reclassified cleanly
    assert catalog_category("tv", "TV Stand for TCL Roku Smart TV, Replacement Leg Stand") == "accessories"
    assert catalog_category("tv", "Deco TV Frames - Ornate Gold Smart Frame Compatible ONLY with Samsung The Frame TV") == "accessories"
    assert catalog_category("tv", "Hyp Friends Television Series Men's 12 Days of Socks") == "other"
    assert catalog_category("tv", "Moebius MMK956 1:8 Joker-1966 Batman TV Series") == "other"
    assert catalog_category("tv", "Avanti 0.7 cu. ft. Countertop.Microwave Oven") == "other"
    assert catalog_category("tv", "SAMSUNG 32-inch Class The Frame TV with Customizable Black Bezel") == "tv"
    assert catalog_category("tv", "SAMSUNG 58-inch 4K Smart LED TV Bundle with Wall Mount") == "tv"

    # Primary category and brand extraction handle multi-device clauses accurately
    assert extract_query_constraints("show me budget tv")["category"] == "tv"
    cast_tv = extract_query_constraints("show me budget TV that can cast from laptop")
    assert cast_tv["category"] == "tv" and cast_tv["budget_oriented"] is True
    apple_cast_tv = extract_query_constraints("show me budget TV that can cast from Apple laptop")
    assert apple_cast_tv["category"] == "tv" and apple_cast_tv["brand"] is None
    samsung_tv = extract_query_constraints("budget TV from Samsung")
    assert samsung_tv["category"] == "tv" and samsung_tv["brand"] == "Samsung"

    assert extract_query_constraints("laptop that can cast to TV")["category"] == "laptop"
    assert extract_query_constraints("wireless headphones for TV watching")["category"] == "headphones"
    assert extract_query_constraints("tv stand for 55 inch tv")["category"] == "accessories"
    assert extract_query_constraints("monitor for my laptop")["category"] == "monitor"
    assert extract_query_constraints("phone with headphone jack")["category"] == "phone"

    # Casting alias expansion fires for display devices, not laptops
    assert "chromecast" in expand_query_aliases("show me budget TV that can cast from laptop").lower()
    assert "chromecast" not in expand_query_aliases("laptop that can cast to TV").lower()
