"""Unit tests for deployment: classifier inference, retrieval, RAG, router, and FastAPI."""

from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi.testclient import TestClient

from catalogsearch.data_collection.label_queries import load_intent_dataset
from catalogsearch.deployment.api import app
from catalogsearch.deployment.predict import IntentClassifierService
from catalogsearch.deployment.rag import (
    GroundedFallbackClient,
    analyze_grounding,
    check_grounding,
    condense_query,
    format_product_context,
    generate_answer,
)
from catalogsearch.deployment.retrieval import ProductRetriever
from catalogsearch.deployment.router import route_query
from catalogsearch.preprocessing.clean_products import clean_product_record
from catalogsearch.training.train_classifier import build_classifier_pipeline


def _sample_retriever() -> ProductRetriever:
    products = [
        clean_product_record(
            {
                "product_id": "p_sony",
                "title": "Sony WH-1000XM5 Wireless ANC Headphones",
                "description": "Premium active noise cancelling Bluetooth headphones.",
                "brand": "Sony",
                "category": "headphones",
                "price": 279.0,
                "rating": 4.8,
                "specs": {"Battery Life": "30 hours", "Connectivity": "Bluetooth 5.2"},
                "source": "test",
            }
        ),
        clean_product_record(
            {
                "product_id": "p_iphone",
                "title": "Apple iPhone 15 Pro Max 256GB Titanium",
                "description": "Flagship Apple smartphone with 256GB storage.",
                "brand": "Apple",
                "category": "smartphone",
                "price": 999.0,
                "rating": 4.9,
                "source": "test",
            }
        ),
        clean_product_record(
            {
                "product_id": "p_charger",
                "title": "Anker 65W USB-C GaN Fast Charger",
                "description": "Compact 65W GaN USB-C charger for laptops and phones.",
                "brand": "Anker",
                "category": "charger",
                "price": 35.0,
                "rating": 4.7,
                "source": "test",
            }
        ),
        clean_product_record(
            {
                "product_id": "p_laptop",
                "title": "ASUS ROG Gaming Laptop RTX 4060 16GB RAM",
                "description": "High performance gaming and programming laptop.",
                "brand": "ASUS",
                "category": "laptop",
                "price": 1199.0,
                "rating": 4.6,
                "specs": {"RAM": "16 GB DDR5", "Processor": "AMD Ryzen 9", "Price (as shown)": "KHR 4,000,000"},
                "source": "test",
            }
        ),
    ]
    return ProductRetriever.from_products(products)


def _sample_classifier() -> IntentClassifierService:
    df = load_intent_dataset()
    pipe = build_classifier_pipeline("logistic_regression")
    pipe.fit(df["query"].astype(str), df["label"].astype(str))
    return IntentClassifierService(model=pipe)


def test_retrieval_methods_return_expected_top_hit():
    retriever = _sample_retriever()
    for method in ("tfidf", "bm25", "dense", "hybrid"):
        hits = retriever.retrieve("sony wh-1000xm5 headphones", method=method, top_k=3)
        assert len(hits) == 3
        assert hits[0]["product_id"] == "p_sony"
        assert hits[0]["retrieval_method"] == method


def test_rag_pipeline_produces_grounded_answer():
    retriever = _sample_retriever()
    res = asyncio.run(
        generate_answer(
            "which headphones have active noise cancelling?",
            top_k=2,
            retriever=retriever,
            llm_client=GroundedFallbackClient(),
        )
    )
    assert isinstance(res["answer"], str) and len(res["answer"]) > 10
    assert len(res["retrieved_products"]) >= 1
    assert res["retrieved_products"][0]["category"] == "headphones"
    assert res["grounded"] is True
    assert check_grounding("Completely unrelated text about gardening", res["retrieved_products"]) is False

    # Category-aware RAG should return laptops when user asks for a budget student laptop
    laptop_res = asyncio.run(
        generate_answer(
            "what is best budget window laptop for student",
            top_k=2,
            retriever=retriever,
            llm_client=GroundedFallbackClient(),
        )
    )
    assert laptop_res["retrieved_products"][0]["category"] == "laptop"
    assert "nan/5" not in laptop_res["answer"].lower()


def test_context_includes_specs_and_features():
    retriever = _sample_retriever()
    sony = retriever.retrieve("sony wh-1000xm5", top_k=1)
    context = format_product_context(sony)
    assert "Specs: Battery Life: 30 hours; Connectivity: Bluetooth 5.2" in context

    # Features come from the product record (list or ';'-separated string)
    with_features = format_product_context(
        [{**sony[0], "features": ["Active noise cancelling", "Multipoint pairing"]}]
    )
    assert "Features: Active noise cancelling; Multipoint pairing" in with_features
    as_string = format_product_context([{**sony[0], "features": "Fast charge; 30h battery"}])
    assert "Features: Fast charge; 30h battery" in as_string

    # Priority specs first, price-like specs dropped so they cannot contradict the price field
    laptop = [p for p in retriever.retrieve("asus rog laptop", top_k=4) if p["product_id"] == "p_laptop"]
    laptop_context = format_product_context(laptop)
    assert "RAM: 16 GB DDR5" in laptop_context and "Processor: AMD Ryzen 9" in laptop_context
    assert "KHR" not in laptop_context


def test_context_marks_missing_specs_and_truncates_long_text():
    no_specs = format_product_context([{"product_id": "x1", "title": "Mystery Phone", "price": 10.0}])
    assert "Specs: not listed in catalog" in no_specs
    assert "Features: not listed in catalog" in no_specs

    long_desc = "word " * 400
    context = format_product_context([{"product_id": "x2", "title": "Long", "description": long_desc}])
    summary = context.split("Summary: ", 1)[1]
    assert 400 < len(summary) <= 504 and summary.endswith("...")


def _laptop_shop_retriever() -> ProductRetriever:
    def item(pid, title, brand, category, price, desc):
        return clean_product_record(
            {
                "product_id": pid,
                "title": title,
                "description": desc,
                "brand": brand,
                "category": category,
                "price": price,
                "rating": 4.5,
                "source": "test",
            }
        )

    return ProductRetriever.from_products(
        [
            item("l_cheap", "Lenovo IdeaPad 5 Laptop 16GB RAM", "Lenovo", "laptop", 749.0, "Great laptop for programming and coding."),
            item("l_pro", "ASUS ROG Gaming Laptop RTX 4060", "ASUS", "laptop", 1199.0, "High performance laptop for programming."),
            item("p_sony", "Sony WH-1000XM5 Wireless Headphones", "Sony", "headphones", 279.0, "Noise cancelling headphones."),
            item("p_charger", "Anker 65W USB-C Fast Charger", "Anker", "charger", 35.0, "Compact GaN charger."),
        ]
    )


def test_condense_query_rewrites_follow_ups():
    history = [
        {"role": "user", "content": "best laptop for programming"},
        {"role": "assistant", "content": "Consider the Lenovo IdeaPad 5."},
    ]
    assert condense_query("what about under $800?", history) == "laptop for programming under $800"
    # Later price replaces the earlier one across a longer conversation
    longer = history + [{"role": "user", "content": "what about under $800?"}]
    assert condense_query("what about under $1000", longer) == "laptop for programming under $1000"
    assert condense_query("with 16GB RAM", history) == "laptop for programming with 16GB RAM"

    # Standalone queries, topic switches and missing history are left untouched
    assert condense_query("how does noise cancelling work?", history) == "how does noise cancelling work?"
    assert condense_query("what about a cheap phone?", history) == "what about a cheap phone?"
    assert condense_query("what about under $800?", None) == "what about under $800?"
    assert condense_query("what about under $800?", [{"role": "user", "content": "hello"}]) == (
        "what about under $800?"
    )


def test_rag_follow_up_keeps_prior_topic_category():
    retriever = _laptop_shop_retriever()
    history = [
        {"role": "user", "content": "best laptop for programming"},
        {"role": "assistant", "content": "The ASUS ROG laptop is a strong option."},
    ]
    follow_up = asyncio.run(
        generate_answer(
            "what about cheaper under $800?",
            history=history,
            top_k=3,
            retriever=retriever,
            llm_client=GroundedFallbackClient(),
        )
    )
    assert follow_up["retrieved_products"]
    assert all(p["category"] == "laptop" for p in follow_up["retrieved_products"])
    assert follow_up["retrieved_products"][0]["product_id"] == "l_cheap"

    # Without history the same follow-up has no topic and drifts to other categories
    no_history = asyncio.run(
        generate_answer(
            "what about cheaper under $800?",
            top_k=3,
            retriever=retriever,
            llm_client=GroundedFallbackClient(),
        )
    )
    assert any(p["category"] != "laptop" for p in no_history["retrieved_products"])


GROUNDING_PRODUCTS = [
    {
        "product_id": "p_sony",
        "title": "Sony WH-1000XM5 Wireless ANC Headphones",
        "brand": "Sony",
        "category": "headphones",
        "price": 279.0,
        "description": "Premium active noise cancelling Bluetooth headphones.",
        "specs": {"Battery Life": "30 hours"},
    },
    {
        "product_id": "amazon:B003VN2Q5A",
        "title": "ASUS ROG Gaming Laptop RTX 4060 16GB RAM",
        "brand": "ASUS",
        "category": "laptop",
        "price": 1199.0,
        "description": "High performance gaming laptop.",
        "specs": {"RAM": "16 GB DDR5"},
    },
]


def test_grounding_accepts_answers_supported_by_retrieved_products():
    answers = [
        "I recommend the Sony WH-1000XM5 at $279 for noise cancelling, with a 30 hours battery.",
        "Go with the Sony WH1000XM5 ($279.00).",  # model code without the hyphen
        "The ASUS ROG Gaming Laptop is $1,199 with 16GB RAM and an RTX 4060.",
        "Option [1] is $279 and option [2] is $1,199.",  # context index references
        "1. **Sony WH-1000XM5** - $279\n2. **ASUS ROG Gaming Laptop** - $1,199",
        "See amazon:B003VN2Q5A for gaming; it runs Microsoft Windows.",
    ]
    for answer in answers:
        detail = analyze_grounding(answer, GROUNDING_PRODUCTS)
        assert detail["grounded"] is True, (answer, detail)
        assert detail["reason"] == "ok"
        assert detail["cited_product_ids"]
        assert check_grounding(answer, GROUNDING_PRODUCTS) is True

    both = analyze_grounding("Sony WH-1000XM5 ($279) vs ASUS ROG Gaming Laptop ($1,199).", GROUNDING_PRODUCTS)
    assert both["cited_product_ids"] == ["p_sony", "amazon:B003VN2Q5A"]
    assert both["unsupported_prices"] == [] and both["unsupported_products"] == []


def test_grounding_rejects_hallucinated_products():
    cases = {
        "I recommend the Sony WH-1000XM6 for travel.": "WH-1000XM6",  # wrong model number
        "The Bose QuietComfort Ultra beats the Sony WH-1000XM5.": "Bose QuietComfort Ultra",  # not retrieved
        "Try the Apple iPhone 16 Pro, or the Sony WH-1000XM5.": "Apple iPhone 16 Pro",
        "The ASUS ROG Gaming Laptop RTX 4090 is great.": "RTX 4090",  # wrong spec variant
        "Sony WH-1000XM5 is solid; also see amazon:ZZ999.": "amazon:ZZ999",  # unknown product id
        "Sony WH-1000XM5 [7] is solid.": "[7]",  # context index out of range
    }
    for answer, expected in cases.items():
        detail = analyze_grounding(answer, GROUNDING_PRODUCTS)
        assert detail["grounded"] is False, answer
        assert detail["reason"] == "unsupported_product"
        assert expected in detail["unsupported_products"], (answer, detail)
        assert check_grounding(answer, GROUNDING_PRODUCTS) is False

    # Retrieved context only has the headphones, so a laptop recommendation is not grounded
    laptop_only = analyze_grounding("The ASUS ROG Gaming Laptop is great.", GROUNDING_PRODUCTS[:1])
    assert laptop_only["grounded"] is False and laptop_only["cited_product_ids"] == []


def test_grounding_rejects_fabricated_prices():
    fake = analyze_grounding("The Sony WH-1000XM5 costs $199 right now.", GROUNDING_PRODUCTS)
    assert fake["grounded"] is False
    assert fake["reason"] == "unsupported_price"
    assert fake["unsupported_prices"] == [199.0]
    assert fake["cited_product_ids"] == ["p_sony"]  # the product is real, only the price is wrong

    # A real price attached to the wrong product is also rejected
    swapped = analyze_grounding("The Sony WH-1000XM5 costs $1,199.", GROUNDING_PRODUCTS)
    assert swapped["grounded"] is False and swapped["unsupported_prices"] == [1199.0]

    # Small rounding is tolerated; larger drift is not
    assert check_grounding("Sony WH-1000XM5 for about $280.", GROUNDING_PRODUCTS) is True
    assert check_grounding("Sony WH-1000XM5 for about $300.", GROUNDING_PRODUCTS) is False

    # A budget the user typed may be repeated, but an invented amount may not
    budget = "Within your $800 budget I found nothing better than the Sony WH-1000XM5 at $279."
    assert check_grounding(budget, GROUNDING_PRODUCTS, query="headphones under $800") is True
    assert check_grounding(budget, GROUNDING_PRODUCTS) is False


def test_grounding_edge_cases_and_rag_payload():
    assert analyze_grounding("", GROUNDING_PRODUCTS)["reason"] == "empty_answer"
    assert analyze_grounding("Sony WH-1000XM5", [])["reason"] == "no_products"
    generic = analyze_grounding("Wireless gaming headphones are great.", GROUNDING_PRODUCTS)
    assert generic["grounded"] is False and generic["reason"] == "no_product_cited"

    res = asyncio.run(
        generate_answer(
            "which headphones have active noise cancelling?",
            top_k=2,
            retriever=_sample_retriever(),
            llm_client=GroundedFallbackClient(),
        )
    )
    assert res["grounded"] is res["grounding"]["grounded"] is True
    assert res["grounding"]["cited_product_ids"]
    assert res["grounding"]["unsupported_prices"] == [] and res["grounding"]["unsupported_products"] == []


def test_router_dispatches_search_and_info(tmp_path: Path):
    clf = _sample_classifier()
    retriever = _sample_retriever()
    log_path = tmp_path / "query_logs.jsonl"

    search_out = asyncio.run(
        route_query(
            "sony wh-1000xm5",
            session_id="s1",
            classifier=clf,
            retriever=retriever,
            llm_client=GroundedFallbackClient(),
            log_path=log_path,
        )
    )
    assert search_out["intent"] == "search"
    assert isinstance(search_out["result"], list)
    assert search_out["result"][0]["product_id"] == "p_sony"

    info_out = asyncio.run(
        route_query(
            "which laptop is best for programming?",
            session_id="s1",
            classifier=clf,
            retriever=retriever,
            llm_client=GroundedFallbackClient(),
            log_path=log_path,
        )
    )
    assert info_out["intent"] == "info"
    assert isinstance(info_out["result"], dict)
    assert "answer" in info_out["result"]
    assert log_path.exists()


def test_fastapi_endpoints(monkeypatch, tmp_path: Path):
    # Redirect feedback writes during tests so real intent_queries.csv is untouched
    temp_csv = tmp_path / "intent_queries.csv"
    temp_csv.write_text("query,label\n\"iphone 15\",search\n", encoding="utf-8")
    from catalogsearch.data_collection import label_queries as lq
    from catalogsearch.deployment import api as api_mod

    monkeypatch.setattr(
        api_mod,
        "add_labeled_query",
        lambda q, lbl: lq.add_labeled_query(q, lbl, path=temp_csv),
    )

    with TestClient(app) as client:
        # Health + CORS preflight for a separate frontend origin (Vite default)
        resp = client.get("/api/v1/health", headers={"Origin": "http://localhost:5173"})
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"
        assert resp.json()["model_loaded"] is True
        assert resp.json()["catalog_size"] > 0
        assert resp.headers.get("access-control-allow-origin") == "http://localhost:5173"

        # Standalone ML intent classification endpoint
        cls_resp = client.post("/api/v1/classify", json={"query": "which laptop is best for coding?"})
        assert cls_resp.status_code == 200
        assert cls_resp.json()["label"] == "info"

        # Direct IR search with category filter
        search_resp = client.post(
            "/api/v1/search",
            json={"query": "sony wh-1000xm5", "method": "hybrid", "top_k": 3, "category": "headphones"},
        )
        assert search_resp.status_code == 200
        body = search_resp.json()
        assert body["count"] == 3
        assert all(item["category"] == "headphones" for item in body["results"])

        # Unified ML-routed query (both /api/v1/query and root /query compatibility alias)
        query_resp = client.post("/api/v1/query", json={"query": "sony wh-1000xm5", "session_id": "test-api"})
        assert query_resp.status_code == 200
        qbody = query_resp.json()
        assert qbody["intent"] == "search"
        assert qbody["route"] == "retrieval"
        assert "confidence" in qbody and isinstance(qbody["result"], list)

        # Catalog browse + single product detail + category facets
        list_resp = client.get("/api/v1/products?category=headphones&page=1&page_size=5&sort=price_asc")
        assert list_resp.status_code == 200
        list_body = list_resp.json()
        assert list_body["total"] > 0
        assert len(list_body["items"]) <= 5

        first_id = list_body["items"][0]["product_id"]
        detail_resp = client.get(f"/api/v1/products/{first_id}")
        assert detail_resp.status_code == 200
        assert detail_resp.json()["product_id"] == first_id

        cat_resp = client.get("/api/v1/categories")
        assert cat_resp.status_code == 200
        assert len(cat_resp.json()["categories"]) > 0

        # Model metadata + analytics + active-learning feedback + OpenAPI schema
        model_resp = client.get("/api/v1/model/info")
        assert model_resp.status_code == 200
        assert model_resp.json()["indices"]["products_indexed"] > 0

        analytics_resp = client.get("/api/v1/analytics")
        assert analytics_resp.status_code == 200
        assert "summary" in analytics_resp.json()
        assert "drift" in analytics_resp.json()

        fb_resp = client.post("/api/v1/feedback", json={"query": "best monitor for coding?", "label": "info"})
        assert fb_resp.status_code == 200
        assert fb_resp.json()["saved"] is True
        assert fb_resp.json()["dataset_size"] == 2

        openapi_resp = client.get("/openapi.json")
        assert openapi_resp.status_code == 200
        assert "/api/v1/query" in openapi_resp.json()["paths"]
