"""ML-driven query router dispatching queries to classical IR or the RAG chatbot."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from catalogsearch import config
from catalogsearch.deployment.predict import IntentClassifierService, classify_intent
from catalogsearch.deployment.rag import BaseLLMClient, generate_answer
from catalogsearch.deployment.retrieval import ProductRetriever, retrieve
from catalogsearch.monitoring.query_logger import log_query_event


async def route_query(
    query: str,
    session_id: str = "default",
    method: str = config.DEFAULT_RETRIEVAL_METHOD,
    top_k: int = config.DEFAULT_TOP_K,
    category: str | None = None,
    max_price: float | None = None,
    history: list[dict[str, str]] | None = None,
    classifier: IntentClassifierService | None = None,
    retriever: ProductRetriever | None = None,
    llm_client: BaseLLMClient | None = None,
    log_path: Path | None = config.QUERY_LOG_PATH,
) -> dict[str, Any]:
    """Module contract:
    1. classify_intent(query)
    2. if label == 'search': call retrieve()
    3. if label == 'info': call generate_answer()
    4. Return {'intent': ..., 'confidence': ..., 'result': ...}
    """
    t0 = time.perf_counter()
    prediction = classifier.predict(query) if classifier is not None else classify_intent(query)
    intent = prediction["label"]
    confidence = float(prediction["confidence"])

    if intent == "search":
        if retriever is not None:
            result: Any = retriever.retrieve(
                query=query,
                method=method,
                top_k=top_k,
                category=category,
                max_price=max_price,
            )
        else:
            from catalogsearch.deployment.retrieval import get_retriever

            result = get_retriever().retrieve(
                query=query,
                method=method,
                top_k=top_k,
                category=category,
                max_price=max_price,
            )
        route_name = "retrieval"
    else:
        rag_k = min(top_k, config.RAG_TOP_K)
        result = await generate_answer(
            query=query,
            history=history,
            top_k=rag_k,
            retriever=retriever,
            llm_client=llm_client,
        )
        route_name = "rag"

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    low_confidence = confidence < config.LOW_CONFIDENCE_THRESHOLD

    if log_path is not None:
        log_query_event(
            query=query,
            intent=intent,
            confidence=confidence,
            latency_ms=latency_ms,
            session_id=session_id,
            route=route_name,
            log_path=log_path,
        )

    return {
        "intent": intent,
        "confidence": round(confidence, 4),
        "low_confidence": low_confidence,
        "route": route_name,
        "latency_ms": latency_ms,
        "result": result,
    }
