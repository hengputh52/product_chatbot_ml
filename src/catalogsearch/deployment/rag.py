"""Grounded RAG pipeline for informational electronics queries."""

from __future__ import annotations

from abc import ABC, abstractmethod
import logging
import math
import re
from typing import Any

import httpx

from catalogsearch import config
from catalogsearch.deployment.retrieval import (
    ProductRetriever,
    expand_query_aliases,
    extract_query_constraints,
    get_retriever,
)
from catalogsearch.preprocessing.text_pipeline import preprocess_tokens

logger = logging.getLogger(__name__)

COMPARE_SPLIT_RE = re.compile(r"\s+(?:vs\.?|versus|and|or)\s+", re.I)
COMPARE_PREFIX_RE = re.compile(
    r"^(?:please\s+)?(?:can\s+you\s+)?(?:compare|comparison\s+of|difference(?:s)?\s+between|"
    r"which\s+is\s+better(?:\s+between)?|choose\s+between|should\s+i\s+(?:buy|get|pick))\s+",
    re.I,
)

SYSTEM_PROMPT = (
    "You are CatalogSearch Assistant, an electronics shopping advisor. "
    "Answer the user's question clearly and concisely using ONLY the retrieved catalog "
    "products provided in the context. Cite relevant product titles and prices when "
    "making recommendations, and never invent specifications or products not in the context. "
    "If a specific model asked about by the user is not in the retrieved catalog context, "
    "explicitly state that it is not currently in stock before comparing or suggesting the "
    "closest available alternatives from the context."
)


def _valid_number(value: Any) -> float | None:
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(num) or math.isinf(num) else num


def format_product_context(products: list[dict[str, Any]]) -> str:
    """Format retrieved products into a grounded prompt context block."""
    if not products:
        return "No matching products were retrieved from the catalog."

    lines: list[str] = []
    for idx, prod in enumerate(products, start=1):
        price_num = _valid_number(prod.get("price"))
        rating_num = _valid_number(prod.get("rating"))
        price = f"${price_num:,.2f}" if price_num is not None else "Price unavailable"
        rating = f"{rating_num:.1f}/5" if rating_num is not None else "No rating"
        desc = (prod.get("description") or "")[:220].strip()
        lines.append(
            f"[{idx}] {prod.get('title', 'Unknown')} | ID: {prod.get('product_id')} | "
            f"Brand: {prod.get('brand', 'Unknown')} | Category: {prod.get('category', 'other')} | "
            f"Price: {price} | Rating: {rating}\n    Summary: {desc}"
        )
    return "\n".join(lines)


class BaseLLMClient(ABC):
    """Abstract async LLM client interface."""

    @abstractmethod
    async def generate(
        self,
        query: str,
        context: str,
        history: list[dict[str, str]] | None = None,
    ) -> str:
        """Return an answer grounded in the supplied context."""


class OpenAIClient(BaseLLMClient):
    """Async OpenAI-compatible Chat Completions client via httpx (OpenAI, Groq, Gemini, etc.)."""

    def __init__(
        self,
        api_key: str = config.OPENAI_API_KEY,
        model: str = config.OPENAI_MODEL,
        base_url: str = config.OPENAI_BASE_URL,
        timeout: float = config.LLM_TIMEOUT_SECONDS,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    async def generate(
        self,
        query: str,
        context: str,
        history: list[dict[str, str]] | None = None,
    ) -> str:
        messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        for turn in history or []:
            if "role" in turn and "content" in turn:
                messages.append({"role": str(turn["role"]), "content": str(turn["content"])})
        messages.append(
            {
                "role": "user",
                "content": f"Catalog Context:\n{context}\n\nUser Question: {query}",
            }
        )
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {"model": self.model, "messages": messages, "temperature": 0.2}
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
            return str(data["choices"][0]["message"]["content"]).strip()


class OllamaClient(BaseLLMClient):
    """Async Ollama /api/chat client via httpx."""

    def __init__(
        self,
        host: str = config.OLLAMA_HOST,
        model: str = config.OLLAMA_MODEL,
        timeout: float = config.LLM_TIMEOUT_SECONDS,
    ) -> None:
        self.host = host.rstrip("/")
        self.model = model
        self.timeout = timeout

    async def generate(
        self,
        query: str,
        context: str,
        history: list[dict[str, str]] | None = None,
    ) -> str:
        messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        for turn in history or []:
            if "role" in turn and "content" in turn:
                messages.append({"role": str(turn["role"]), "content": str(turn["content"])})
        messages.append(
            {
                "role": "user",
                "content": f"Catalog Context:\n{context}\n\nUser Question: {query}",
            }
        )
        payload = {"model": self.model, "messages": messages, "stream": False}
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(f"{self.host}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
            return str(data["message"]["content"]).strip()


class GroundedFallbackClient(BaseLLMClient):
    """Deterministic extractive fallback used when no external LLM server is reachable."""

    async def generate(
        self,
        query: str,
        context: str,
        history: list[dict[str, str]] | None = None,
    ) -> str:
        lines = [line.strip() for line in context.splitlines() if line.strip().startswith("[")]
        if not lines:
            return (
                f"I could not find matching products in the catalog to answer '{query}'. "
                "Try broadening your query or specifying a category (phone, laptop, PC, headphones, charger, power bank)."
            )
        bullets = "\n".join(f"- {line}" for line in lines[:3])
        return (
            f"Based on the CatalogSearch inventory for your question (\"{query}\"), "
            f"here are the most relevant options to consider:\n{bullets}\n"
            "Compare their specifications, brand, and price to pick the best fit for your needs."
        )


def check_grounding(answer: str, retrieved_products: list[dict[str, Any]]) -> bool:
    """Verify whether the generated answer references terms from retrieved catalog products."""
    if not answer or not retrieved_products:
        return False

    answer_tokens = set(preprocess_tokens(answer, keep_intent_words=False))
    if not answer_tokens:
        return False

    for prod in retrieved_products:
        title_tokens = set(preprocess_tokens(str(prod.get("title") or ""), keep_intent_words=False))
        pid = str(prod.get("product_id") or "").lower()
        if pid and pid in answer.lower():
            return True
        if len(answer_tokens & title_tokens) >= 2:
            return True
    return False


def _select_llm_client(provider: str | None = None) -> BaseLLMClient:
    selected = (provider or config.LLM_PROVIDER or "fallback").lower()
    if selected == "openai" and config.OPENAI_API_KEY:
        return OpenAIClient()
    if selected == "ollama" and config.OLLAMA_HOST:
        return OllamaClient()
    return GroundedFallbackClient()


def split_comparison_query(query: str) -> list[str]:
    """Split 'compare X and/vs Y' queries into separate product sub-queries."""
    text = str(query or "").strip().rstrip("?!.")
    has_explicit_vs = bool(re.search(r"\b(?:vs\.?|versus)\b", text, re.I))
    stripped = COMPARE_PREFIX_RE.sub("", text).strip()
    has_compare_prefix = stripped != text
    if not (has_explicit_vs or has_compare_prefix):
        return []
    parts = [p.strip(" ,;:-") for p in COMPARE_SPLIT_RE.split(stripped) if p.strip(" ,;:-")]
    return parts[:3] if len(parts) >= 2 else []


def _retrieve_single_arm(
    query: str,
    retriever: ProductRetriever,
    top_k: int,
    inferred_cat: str | None,
    max_price: float | None,
) -> list[dict[str, Any]]:
    expanded_query = expand_query_aliases(query)
    candidates = retriever.retrieve(
        query=expanded_query,
        method="hybrid",
        top_k=top_k,
        category=inferred_cat,
        max_price=max_price,
    )
    if not candidates and max_price is not None:
        candidates = retriever.retrieve(
            query=expanded_query,
            method="hybrid",
            top_k=top_k,
            category=inferred_cat,
        )
    if not candidates:
        candidates = retriever.retrieve(
            query=expanded_query,
            method="hybrid",
            top_k=top_k,
        )
    return candidates


def _retrieve_for_rag(
    query: str,
    retriever: ProductRetriever,
    top_k: int,
) -> list[dict[str, Any]]:
    """Retrieve grounded products using hybrid search + inferred category/budget constraints."""
    constraints = extract_query_constraints(query)
    inferred_cat = constraints["category"]
    max_price = constraints["max_price"]
    budget_oriented = constraints["budget_oriented"]

    # For comparison queries ("compare X and/vs Y"), retrieve each item separately and interleave
    sub_queries = split_comparison_query(query)
    if sub_queries:
        per_arm_k = max(top_k, 4)
        arm_results: list[list[dict[str, Any]]] = []
        for sub_q in sub_queries:
            sub_cat = extract_query_constraints(sub_q)["category"] or inferred_cat
            arm_results.append(
                _retrieve_single_arm(
                    query=sub_q,
                    retriever=retriever,
                    top_k=per_arm_k,
                    inferred_cat=sub_cat,
                    max_price=max_price,
                )
            )
        merged: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for rank in range(per_arm_k):
            for hits in arm_results:
                if rank < len(hits):
                    prod = hits[rank]
                    pid = str(prod.get("product_id", ""))
                    if pid and pid not in seen_ids:
                        seen_ids.add(pid)
                        merged.append(prod)
                        if len(merged) >= top_k:
                            return merged
        if merged:
            return merged[:top_k]

    candidate_k = max(top_k * 4, 20) if budget_oriented else top_k
    candidates = _retrieve_single_arm(
        query=query,
        retriever=retriever,
        top_k=candidate_k,
        inferred_cat=inferred_cat,
        max_price=max_price,
    )

    # When user asks for "budget" / "cheap" / "affordable", prioritize affordable relevant options
    if budget_oriented and len(candidates) > 1:
        priced = [c for c in candidates if _valid_number(c.get("price")) is not None]
        if priced:
            prices = [float(c["price"]) for c in priced]
            min_p, max_p = min(prices), max(prices)
            span = max(max_p - min_p, 1.0)
            scored = []
            for idx, item in enumerate(priced):
                rel_rank_score = 1.0 - (idx / max(len(priced), 1))
                affordability = 1.0 - ((float(item["price"]) - min_p) / span)
                combined = 0.45 * rel_rank_score + 0.55 * affordability
                scored.append((combined, item))
            scored.sort(key=lambda pair: pair[0], reverse=True)
            candidates = [item for _, item in scored]

    return candidates[:top_k]


async def generate_answer(
    query: str,
    history: list[dict[str, str]] | None = None,
    top_k: int = config.RAG_TOP_K,
    retriever: ProductRetriever | None = None,
    llm_client: BaseLLMClient | None = None,
) -> dict[str, Any]:
    """Module contract: returns {'answer': str, 'retrieved_products': [...], 'grounded': bool}."""
    active_retriever = retriever or get_retriever()
    retrieved_products = _retrieve_for_rag(query=query, retriever=active_retriever, top_k=top_k)
    context = format_product_context(retrieved_products)

    client = llm_client or _select_llm_client()
    try:
        answer = await client.generate(query=query, context=context, history=history)
    except Exception as exc:
        logger.warning("LLM provider failed (%s); falling back to grounded extractive summary.", exc)
        fallback = GroundedFallbackClient()
        answer = await fallback.generate(query=query, context=context, history=history)

    grounded = check_grounding(answer, retrieved_products)
    return {
        "answer": answer,
        "retrieved_products": retrieved_products,
        "grounded": grounded,
    }
