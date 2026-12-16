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
    MAX_PRICE_RE,
    ProductRetriever,
    extract_query_constraints,
    get_retriever,
)
from catalogsearch.preprocessing.text_pipeline import preprocess_tokens

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are CatalogSearch Assistant, an electronics shopping advisor. "
    "Answer the user's question clearly and concisely using ONLY the retrieved catalog "
    "products provided in the context. Cite relevant product titles and prices when "
    "making recommendations, and quote prices exactly as listed. "
    "Use the Specs and Features lines to answer technical questions. If a spec or feature "
    "is marked 'not listed in catalog' or is absent, say it is not listed in the catalog; "
    "never guess it, and never invent specifications or products not in the context."
)

NOT_LISTED = "not listed in catalog"
MAX_CONTEXT_DESCRIPTION_CHARS = 500
MAX_CONTEXT_SPECS = 10
MAX_CONTEXT_FEATURES = 6
MAX_SPEC_VALUE_CHARS = 80

# Spec keys most useful for buying questions, in display priority order.
_PRIORITY_SPEC_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat, re.IGNORECASE)
    for pat in (
        r"\bram\b|memory installed|memory size",
        r"processor|\bcpu\b|chipset",
        r"storage|hard drive|hard disk|flash memory|\bssd\b",
        r"screen size|display size|display type|display technology|screen type",
        r"resolution",
        r"graphics|\bgpu\b",
        r"battery",
        r"watt|power|output",
        r"operating system|\bos\b",
        r"connectivity|wireless|bluetooth|noise",
        r"weight",
        r"color",
    )
)
# Price-like spec keys are dropped so they cannot contradict the catalog price field.
_SKIPPED_SPEC_KEY_RE = re.compile(r"price|date first available|^stock$|^brand( name)?$", re.IGNORECASE)


def _valid_number(value: Any) -> float | None:
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(num) or math.isinf(num) else num


def _clip(text: str, limit: int) -> str:
    """Collapse whitespace and cut at a word boundary once text exceeds limit."""
    text = " ".join(str(text).split())
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return f"{cut}..."


def _spec_priority(key: str) -> int:
    for rank, pattern in enumerate(_PRIORITY_SPEC_PATTERNS):
        if pattern.search(key):
            return rank
    return len(_PRIORITY_SPEC_PATTERNS)


def format_specs(specs: Any, max_items: int = MAX_CONTEXT_SPECS) -> str:
    """Render the most decision-relevant specs as 'Key: value; ...' (empty string if none)."""
    if not isinstance(specs, dict):
        return ""
    entries: list[tuple[int, int, str, str]] = []
    seen_values: set[str] = set()
    for order, (key, value) in enumerate(specs.items()):
        key_text = " ".join(str(key).split())
        value_text = _clip(value, MAX_SPEC_VALUE_CHARS) if value is not None else ""
        if not key_text or not value_text or _SKIPPED_SPEC_KEY_RE.search(key_text):
            continue
        value_key = value_text.lower()
        if value_key in seen_values:  # e.g. 'Special Feature' / 'Special Features'
            continue
        seen_values.add(value_key)
        entries.append((_spec_priority(key_text), order, key_text, value_text))
    entries.sort(key=lambda item: (item[0], item[1]))
    return "; ".join(f"{key}: {value}" for _, _, key, value in entries[:max_items])


def format_features(features: Any, max_items: int = MAX_CONTEXT_FEATURES) -> str:
    """Render product feature bullets (list or ';'/newline separated string) as 'a; b; c'."""
    if features is None:
        return ""
    if isinstance(features, str):
        items = re.split(r"[;\n]+", features)
    elif isinstance(features, (list, tuple, set)):
        items = [str(item) for item in features]
    else:
        return ""
    cleaned = [_clip(item, 100) for item in items if str(item).strip()]
    return "; ".join(cleaned[:max_items])


def format_product_context(products: list[dict[str, Any]]) -> str:
    """Format retrieved products (with specs & features) into a grounded prompt context block."""
    if not products:
        return "No matching products were retrieved from the catalog."

    lines: list[str] = []
    for idx, prod in enumerate(products, start=1):
        price_num = _valid_number(prod.get("price"))
        rating_num = _valid_number(prod.get("rating"))
        price = f"${price_num:,.2f}" if price_num is not None else "Price unavailable"
        rating = f"{rating_num:.1f}/5" if rating_num is not None else "No rating"
        desc = _clip(prod.get("description") or "", MAX_CONTEXT_DESCRIPTION_CHARS)
        specs = format_specs(prod.get("specs")) or NOT_LISTED
        features = format_features(prod.get("features")) or NOT_LISTED
        lines.append(
            f"[{idx}] {prod.get('title', 'Unknown')} | ID: {prod.get('product_id')} | "
            f"Brand: {prod.get('brand', 'Unknown')} | Category: {prod.get('category', 'other')} | "
            f"Price: {price} | Rating: {rating}\n"
            f"    Specs: {specs}\n"
            f"    Features: {features}\n"
            f"    Summary: {desc or NOT_LISTED}"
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


# ---------------------------------------------------------------------------
# History-aware query condensing (rule-based, no extra LLM call)
# ---------------------------------------------------------------------------
_LEADING_CUE_RE = re.compile(
    r"^\s*(?:(?:and|also|but|so|then|ok(?:ay)?|what\s+about|how\s+about|what\s+if)\b[\s,]*)+",
    re.IGNORECASE,
)
_REFINEMENT_START_RE = re.compile(
    r"^\s*(?:only|just|with|without|under|below|over|above|around|less\s+than|more\s+than|up\s+to|"
    r"cheaper|lower|higher|bigger|smaller|better|more|less|any|something|anything)\b",
    re.IGNORECASE,
)
_ANAPHORA_RE = re.compile(
    r"\b(?:it|its|that|this|those|these|them|one|ones|same|similar|alternatives?|instead)\b",
    re.IGNORECASE,
)
_QUESTION_START_RE = re.compile(
    r"^\s*(?:how|what|why|which|who|when|where|is|are|does|do|can|should|will)\b", re.IGNORECASE
)
_LEADING_FILLER_RE = re.compile(
    r"^\s*(?:(?:what|which)\s+(?:is|are)\s+|(?:can|could)\s+you\s+|please\s+|(?:recommend|suggest|show|find)\s+(?:me\s+)?|"
    r"i\s+(?:need|want|am\s+looking\s+for|'m\s+looking\s+for)\s+|the\s+|a\s+|an\s+|some\s+|best\s+|top\s+)+",
    re.IGNORECASE,
)
_CHEAPER_RE = re.compile(r"\bcheaper\b", re.IGNORECASE)
MAX_FOLLOW_UP_WORDS = 3


def _has_category(text: str) -> bool:
    return extract_query_constraints(text)["category"] is not None


def _is_follow_up(query: str) -> bool:
    """Heuristically decide whether a query only makes sense given earlier turns."""
    if _has_category(query):
        return False  # names its own device type -> standalone (user switched topic)
    if _LEADING_CUE_RE.match(query) or _REFINEMENT_START_RE.match(query):
        return True
    if _ANAPHORA_RE.search(query):
        return True
    if MAX_PRICE_RE.search(query) and len(query.split()) <= 6:
        return True
    if _QUESTION_START_RE.match(query):
        return False
    return len(query.split()) <= MAX_FOLLOW_UP_WORDS


def _merge_follow_up(query: str, anchor: str | None) -> str:
    """Fold a follow-up query into the previous standalone topic (anchor)."""
    if not anchor or not _is_follow_up(query):
        return query
    follow = _LEADING_CUE_RE.sub("", query).strip(" ?!.,")
    follow = _CHEAPER_RE.sub("cheap", follow)
    base = MAX_PRICE_RE.sub("", anchor) if MAX_PRICE_RE.search(follow) else anchor
    return " ".join(f"{base} {follow}".split())


def _topic_of(query: str) -> str:
    """Strip question filler so a past query reads like a product topic."""
    return _LEADING_FILLER_RE.sub("", query).strip(" ?!.,")


def condense_query(query: str, history: list[dict[str, str]] | None = None) -> str:
    """Rewrite a follow-up into a standalone retrieval query using prior user turns.

    Example: ["best laptop for programming"] + "what about under $800?"
    -> "laptop for programming under $800". Standalone queries are returned unchanged.
    """
    if not history:
        return query
    anchor: str | None = None
    for turn in history:
        if str(turn.get("role", "")).lower() != "user":
            continue
        content = str(turn.get("content") or "").strip()
        if not content:
            continue
        merged = _merge_follow_up(content, anchor)
        if _has_category(merged):
            anchor = _topic_of(merged)
    return _merge_follow_up(query, anchor)


def _retrieve_for_rag(
    query: str,
    retriever: ProductRetriever,
    top_k: int,
    history: list[dict[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Retrieve grounded products using hybrid search + inferred category/budget constraints.

    Follow-up questions are first condensed with `history` so they keep the prior topic.
    """
    query = condense_query(query, history)
    constraints = extract_query_constraints(query)
    inferred_cat = constraints["category"]
    max_price = constraints["max_price"]
    budget_oriented = constraints["budget_oriented"]

    # Normalize common singular typo ("window laptop" -> "windows laptop") for lexical matching
    expanded_query = query
    if "window " in f"{query.lower()} " and "windows" not in query.lower():
        expanded_query = f"{query} windows"

    candidate_k = max(top_k * 4, 20) if budget_oriented else top_k
    candidates = retriever.retrieve(
        query=expanded_query,
        method="hybrid",
        top_k=candidate_k,
        category=inferred_cat,
        max_price=max_price,
    )

    # Relax filters progressively if strict filtering yields too few matches
    if not candidates and max_price is not None:
        candidates = retriever.retrieve(
            query=expanded_query,
            method="hybrid",
            top_k=candidate_k,
            category=inferred_cat,
        )
    if not candidates:
        candidates = retriever.retrieve(
            query=expanded_query,
            method="hybrid",
            top_k=candidate_k,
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
    retrieved_products = _retrieve_for_rag(
        query=query, retriever=active_retriever, top_k=top_k, history=history
    )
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
