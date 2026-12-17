"""Grounded RAG pipeline for informational electronics queries."""

from __future__ import annotations

from abc import ABC, abstractmethod
import asyncio
from collections.abc import AsyncIterator
import json
import logging
import math
import re
from typing import Any

import httpx

from catalogsearch import config
from catalogsearch.deployment.retrieval import (
    MAX_PRICE_RE,
    ProductRetriever,
    expand_query_aliases,
    extract_query_constraints,
    get_retriever,
)
from catalogsearch.preprocessing.text_pipeline import normalize_text, preprocess_tokens, tokenize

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
    "making recommendations, and quote prices exactly as listed. "
    "Use the Specs and Features lines to answer technical questions. If a spec or feature "
    "is marked 'not listed in catalog' or is absent, say it is not listed in the catalog; "
    "never guess it, and never invent specifications or products not in the context. "
    "If a specific model asked about by the user is not in the retrieved catalog context, "
    "explicitly state that it is not currently in stock before comparing or suggesting the "
    "closest available alternatives from the context."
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
    "making recommendations, and never invent specifications or products not in the context. "
    "If a specific model asked about by the user is not in the retrieved catalog context, "
    "explicitly state that it is not currently in stock before comparing or suggesting the "
    "closest available alternatives from the context.\n\n"
    "Formatting guidelines (use clean GitHub-Flavored Markdown):\n"
    "- Start with a brief, direct recommendation or answer (1-2 sentences).\n"
    "- When comparing products or listing 2 or more product options, present them in a clean "
    "Markdown table with concise columns (e.g., `| Product | Price | Highlights |` or "
    "query-relevant spec columns such as RAM, Storage, Display, Rating).\n"
    "- Format Markdown tables strictly on consecutive lines: NEVER put blank lines between "
    "the header row, separator row (`|---|---|---|`), and data rows, and put one blank line "
    "before and after the table.\n"
    "- Keep table cells concise and scannable; avoid line breaks or unescaped `|` characters "
    "inside table cells.\n"
    "- Use short bullet points for key tradeoffs or buying advice when helpful, and use `###` "
    "headings sparingly for clear sections."
)

_TABLE_SEPARATOR_CELL_RE = re.compile(r"^:?-{1,}:?$")
_FALLBACK_HEADER_RE = re.compile(
    r"^\[(\d+)\]\s+(.+?)\s*\|\s*ID:\s*(.+?)\s*\|\s*Brand:\s*(.+?)\s*\|\s*"
    r"Category:\s*(.+?)\s*\|\s*Price:\s*(.+?)\s*\|\s*Rating:\s*(.+)$"
)
# Price-like spec keys are dropped so they cannot contradict the catalog price field.
_SKIPPED_SPEC_KEY_RE = re.compile(r"price|date first available|^stock$|^brand( name)?$", re.IGNORECASE)


def _is_table_separator_line(line: str) -> bool:
    stripped = line.strip()
    if "|" not in stripped or "-" not in stripped:
        return False
    inner = stripped
    if inner.startswith("|"):
        inner = inner[1:]
    if inner.endswith("|"):
        inner = inner[:-1]
    cells = [c.strip() for c in inner.split("|")]
    if not cells:
        return False
    has_outer_pipes = stripped.startswith("|") and stripped.endswith("|")
    if not has_outer_pipes and len(cells) < 2:
        return False
    return all(bool(_TABLE_SEPARATOR_CELL_RE.match(c)) for c in cells)


def _is_table_pipe_row(line: str) -> bool:
    stripped = line.strip()
    if not stripped or "|" not in stripped:
        return False
    if stripped.startswith(("#", ">", "```")):
        return False
    if re.match(r"^[-*+•]\s+", stripped) or re.match(r"^\d+[.)]\s+", stripped):
        return False
    return True


def _next_non_blank(lines: list[str], start: int) -> int:
    idx = start
    while idx < len(lines) and not lines[idx].strip():
        idx += 1
    return idx


def normalize_markdown_answer(text: str) -> str:
    """Normalize LLM Markdown so tables never break across blank lines or attach to prose."""
    if not text:
        return ""

    raw_lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    out: list[str] = []
    in_code_fence = False
    i = 0

    while i < len(raw_lines):
        line = raw_lines[i]
        stripped = line.strip()

        if stripped.startswith("```"):
            in_code_fence = not in_code_fence
            out.append(line)
            i += 1
            continue

        if in_code_fence:
            out.append(line)
            i += 1
            continue

        # Detect start of a Markdown table (header + optional blank lines + separator)
        if _is_table_pipe_row(line) and not _is_table_separator_line(line):
            sep_idx = _next_non_blank(raw_lines, i + 1)
            if sep_idx < len(raw_lines) and _is_table_separator_line(raw_lines[sep_idx]):
                header_cols = len([c for c in stripped.strip("|").split("|")])

                def _matches_table_row(candidate: str) -> bool:
                    if not _is_table_pipe_row(candidate):
                        return False
                    cand_stripped = candidate.strip()
                    if cand_stripped.startswith("|"):
                        return True
                    return len(cand_stripped.strip("|").split("|")) >= max(2, header_cols)

                # Ensure one blank line before the table if preceded by non-empty content
                if out and out[-1].strip():
                    out.append("")

                out.append(stripped)
                out.append(raw_lines[sep_idx].strip())

                j = sep_idx + 1
                while j < len(raw_lines):
                    if not raw_lines[j].strip():
                        nxt = _next_non_blank(raw_lines, j + 1)
                        if (
                            nxt < len(raw_lines)
                            and _matches_table_row(raw_lines[nxt])
                            and not _is_table_separator_line(raw_lines[nxt])
                        ):
                            # Check that nxt isn't the header of a brand-new separate table
                            after_nxt = _next_non_blank(raw_lines, nxt + 1)
                            if after_nxt < len(raw_lines) and _is_table_separator_line(raw_lines[after_nxt]):
                                break
                            j = nxt
                        else:
                            break

                    if not _matches_table_row(raw_lines[j]):
                        break
                    if _is_table_separator_line(raw_lines[j]):
                        j += 1
                        continue
                    after_j = _next_non_blank(raw_lines, j + 1)
                    if after_j < len(raw_lines) and _is_table_separator_line(raw_lines[after_j]):
                        break
                    out.append(raw_lines[j].strip())
                    j += 1

                # Ensure one blank line after the table if followed immediately by non-empty content
                if j < len(raw_lines) and raw_lines[j].strip():
                    out.append("")
                i = j
                continue

        out.append(line)
        i += 1

    normalized = "\n".join(out)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def _escape_table_cell(value: str) -> str:
    cleaned = re.sub(r"\s+", " ", str(value or "")).strip()
    return cleaned.replace("|", "·")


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


# ---------------------------------------------------------------------------
# LLM clients (shared HTTP pool, provider tagging, token streaming)
# ---------------------------------------------------------------------------
HTTP_MAX_CONNECTIONS = 20
HTTP_MAX_KEEPALIVE_CONNECTIONS = 10
_STREAM_CHUNK_RE = re.compile(r"\S+\s*")

_http_client: httpx.AsyncClient | None = None
_http_client_loop: asyncio.AbstractEventLoop | None = None


def get_http_client() -> httpx.AsyncClient:
    """Return the process-wide pooled AsyncClient (rebuilt if closed or the event loop changed)."""
    global _http_client, _http_client_loop
    loop = asyncio.get_running_loop()
    if _http_client is None or _http_client.is_closed or _http_client_loop is not loop:
        _http_client = httpx.AsyncClient(
            limits=httpx.Limits(
                max_connections=HTTP_MAX_CONNECTIONS,
                max_keepalive_connections=HTTP_MAX_KEEPALIVE_CONNECTIONS,
            )
        )
        _http_client_loop = loop
    return _http_client


async def close_http_client() -> None:
    """Close the shared pool (call from the app's shutdown hook)."""
    global _http_client, _http_client_loop
    client, loop = _http_client, _http_client_loop
    _http_client = _http_client_loop = None
    if client is not None and not client.is_closed and loop is asyncio.get_running_loop():
        await client.aclose()


def _build_messages(query: str, context: str, history: list[dict[str, str]] | None) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in history or []:
        if "role" in turn and "content" in turn:
            messages.append({"role": str(turn["role"]), "content": str(turn["content"])})
    messages.append({"role": "user", "content": f"Catalog Context:\n{context}\n\nUser Question: {query}"})
    return messages


class BaseLLMClient(ABC):
    """Abstract async LLM client interface."""

    provider: str = "unknown"

    @abstractmethod
    async def generate(
        self,
        query: str,
        context: str,
        history: list[dict[str, str]] | None = None,
    ) -> str:
        """Return an answer grounded in the supplied context."""

    async def generate_stream(
        self,
        query: str,
        context: str,
        history: list[dict[str, str]] | None = None,
    ) -> AsyncIterator[str]:
        """Yield the answer in chunks; default implementation splits the full answer by word."""
        answer = await self.generate(query=query, context=context, history=history)
        for chunk in _STREAM_CHUNK_RE.findall(answer):
            yield chunk


class _HttpLLMClient(BaseLLMClient):
    """Base for clients that talk HTTP; uses the shared pool unless a client is injected."""

    def __init__(self, timeout: float, http_client: httpx.AsyncClient | None = None) -> None:
        self.timeout = timeout
        self._injected_client = http_client

    def _http(self) -> httpx.AsyncClient:
        return self._injected_client or get_http_client()


class OpenAIClient(_HttpLLMClient):
    """Async OpenAI-compatible Chat Completions client via httpx (OpenAI, Groq, Gemini, etc.)."""

    provider = "openai"

    def __init__(
        self,
        api_key: str = config.OPENAI_API_KEY,
        model: str = config.OPENAI_MODEL,
        base_url: str = config.OPENAI_BASE_URL,
        timeout: float = config.LLM_TIMEOUT_SECONDS,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(timeout=timeout, http_client=http_client)
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")

    def _request(self, query: str, context: str, history: list[dict[str, str]] | None, stream: bool):
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": _build_messages(query, context, history),
            "temperature": 0.2,
        }
        if stream:
            payload["stream"] = True
        return {"url": f"{self.base_url}/chat/completions", "headers": headers, "json": payload}

    async def generate(
        self,
        query: str,
        context: str,
        history: list[dict[str, str]] | None = None,
    ) -> str:
        resp = await self._http().post(**self._request(query, context, history, stream=False), timeout=self.timeout)
        resp.raise_for_status()
        return str(resp.json()["choices"][0]["message"]["content"]).strip()

    async def generate_stream(
        self,
        query: str,
        context: str,
        history: list[dict[str, str]] | None = None,
    ) -> AsyncIterator[str]:
        request = self._request(query, context, history, stream=True)
        async with self._http().stream("POST", timeout=self.timeout, **request) as resp:
            if resp.status_code >= 400:
                await resp.aread()
                resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    delta = json.loads(data)["choices"][0]["delta"].get("content")
                except (json.JSONDecodeError, KeyError, IndexError, TypeError):
                    continue
                if delta:
                    yield str(delta)


class OllamaClient(_HttpLLMClient):
    """Async Ollama /api/chat client via httpx."""

    provider = "ollama"

    def __init__(
        self,
        host: str = config.OLLAMA_HOST,
        model: str = config.OLLAMA_MODEL,
        timeout: float = config.LLM_TIMEOUT_SECONDS,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(timeout=timeout, http_client=http_client)
        self.host = host.rstrip("/")
        self.model = model

    def _payload(
        self, query: str, context: str, history: list[dict[str, str]] | None, stream: bool
    ) -> dict[str, Any]:
        return {"model": self.model, "messages": _build_messages(query, context, history), "stream": stream}

    async def generate(
        self,
        query: str,
        context: str,
        history: list[dict[str, str]] | None = None,
    ) -> str:
        resp = await self._http().post(
            f"{self.host}/api/chat",
            json=self._payload(query, context, history, stream=False),
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return str(resp.json()["message"]["content"]).strip()

    async def generate_stream(
        self,
        query: str,
        context: str,
        history: list[dict[str, str]] | None = None,
    ) -> AsyncIterator[str]:
        payload = self._payload(query, context, history, stream=True)
        async with self._http().stream("POST", f"{self.host}/api/chat", json=payload, timeout=self.timeout) as resp:
            if resp.status_code >= 400:
                await resp.aread()
                resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                content = (event.get("message") or {}).get("content")
                if content:
                    yield str(content)
                if event.get("done"):
                    break


class GroundedFallbackClient(BaseLLMClient):
    """Deterministic extractive fallback used when no external LLM server is reachable."""

    provider = "fallback"
    @staticmethod
    def _parse_context_entries(context: str) -> list[dict[str, str]]:
        entries: list[dict[str, str]] = []
        raw_lines = context.splitlines()
        idx = 0
        while idx < len(raw_lines):
            stripped = raw_lines[idx].strip()
            match = _FALLBACK_HEADER_RE.match(stripped)
            if match:
                summary = ""
                if idx + 1 < len(raw_lines) and raw_lines[idx + 1].strip().startswith("Summary:"):
                    summary = raw_lines[idx + 1].strip()[len("Summary:") :].strip()
                    idx += 1
                entries.append(
                    {
                        "num": match.group(1),
                        "title": match.group(2).strip(),
                        "product_id": match.group(3).strip(),
                        "brand": match.group(4).strip(),
                        "category": match.group(5).strip(),
                        "price": match.group(6).strip(),
                        "rating": match.group(7).strip(),
                        "summary": summary,
                    }
                )
            idx += 1
        return entries

    async def generate(
        self,
        query: str,
        context: str,
        history: list[dict[str, str]] | None = None,
    ) -> str:
        entries = self._parse_context_entries(context)
        if entries:
            top_entries = entries[:5]
            show_rating = any(
                e["rating"] and e["rating"].lower() != "no rating" for e in top_entries
            )

            if show_rating:
                table_lines = [
                    "| Product | Price | Rating | Highlights |",
                    "| --- | --- | --- | --- |",
                ]
            else:
                table_lines = [
                    "| Product | Price | Highlights |",
                    "| --- | --- | --- |",
                ]

            for entry in top_entries:
                title = _escape_table_cell(entry["title"])
                price = _escape_table_cell(entry["price"])
                rating = _escape_table_cell(entry["rating"])
                brand = _escape_table_cell(entry["brand"])
                summary = _escape_table_cell(entry["summary"])
                if len(summary) > 140:
                    summary = f"{summary[:137].rstrip()}..."
                highlight_parts = [
                    part
                    for part in (
                        brand if brand and brand.lower() != "unknown" else "",
                        summary,
                    )
                    if part
                ]
                highlights = " · ".join(highlight_parts) or _escape_table_cell(entry["category"])
                product_cell = f"[{entry['num']}] **{title}**"
                if show_rating:
                    table_lines.append(f"| {product_cell} | {price} | {rating} | {highlights} |")
                else:
                    table_lines.append(f"| {product_cell} | {price} | {highlights} |")

            table_md = "\n".join(table_lines)
            return (
                f'Based on the CatalogSearch catalog for your question ("{query}"), '
                f"here are the most relevant options to consider:\n\n"
                f"{table_md}\n\n"
                "Compare their specifications, brand, and price to pick the best fit for your needs."
            )

        lines = [line.strip() for line in context.splitlines() if line.strip().startswith("[")]
        if not lines:
            return (
                f"I could not find matching products in the catalog to answer '{query}'. "
                "Try broadening your query or specifying a category (phone, laptop, PC, headphones, charger, power bank)."
            )
        bullets = "\n".join(f"- {line}" for line in lines[:3])
        return (
            f"Based on the CatalogSearch inventory for your question (\"{query}\"), "
            f"here are the most relevant options to consider:\n\n{bullets}\n\n"
            "Compare their specifications, brand, and price to pick the best fit for your needs."
        )


# ---------------------------------------------------------------------------
# Grounding verification (product references + cited prices)
# ---------------------------------------------------------------------------
PRICE_TOLERANCE_ABS = 1.0
PRICE_TOLERANCE_REL = 0.01
MAX_MENTION_NAME_TOKENS = 4

# Brand and product-line words that start a product mention ("Sony WH-1000XM5", "iPhone 15 Pro").
KNOWN_BRANDS: frozenset[str] = frozenset(
    {
        "apple", "samsung", "sony", "bose", "jbl", "dell", "hp", "lenovo", "asus", "acer", "msi",
        "microsoft", "google", "xiaomi", "huawei", "oppo", "vivo", "oneplus", "honor", "realme",
        "redmi", "lg", "anker", "logitech", "nokia", "motorola", "razer", "beats", "sennheiser",
        "garmin", "fitbit", "toshiba", "canon", "epson", "tcl", "vizio", "hisense", "boat",
        "iphone", "ipad", "macbook", "airpods", "galaxy", "pixel", "thinkpad", "ideapad",
        "surface", "xps", "inspiron", "latitude", "zenbook", "vivobook", "rog", "predator",
        "legion", "pavilion", "spectre", "omen", "chromebook",
    }
)  # fmt: skip
_PLATFORM_WORDS = frozenset(
    {"windows", "android", "ios", "macos", "os", "chrome", "play", "store", "assistant", "pay", "music", "office"}
)
_UNIT_TOKEN_RE = re.compile(
    r"^\d+(?:gb|tb|mb|kb|w|kw|wh|mah|hz|khz|mhz|ghz|mm|cm|m|v|a|ah|mp|nm|k|g|h|hr|hrs|ms|x|px|p|in|inch|"
    r"st|nd|rd|th|e)?$"
)
_UNIT_WORDS = frozenset({"gb", "tb", "mb", "w", "wh", "mah", "hz", "ghz", "mhz", "mm", "cm", "inch", "mp", "v"})
_LEADING_NUMBER_RE = re.compile(r"\d+")
_PRICE_PREFIX_RE = re.compile(r"(?:\$|\busd\s*)\s?(\d[\d,]*(?:\.\d+)?)", re.IGNORECASE)
_PRICE_SUFFIX_RE = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(?:usd|dollars?)\b", re.IGNORECASE)
_PRODUCT_ID_RE = re.compile(r"\b[a-z][a-z0-9_]*:[A-Za-z0-9][A-Za-z0-9_.-]*")
_INDEX_REF_RE = re.compile(r"\[(\d{1,2})\]")
# Series numbers such as "RTX 4090" / "XPS 9520" (years excluded)
_SERIES_NUMBER_RE = re.compile(r"\b([A-Z]{2,}[A-Za-z]*)\s+((?!(?:19|20)\d{2}\b)\d{3,5})[A-Za-z]*\b")
_SENTENCE_SPLIT_RE = re.compile(r"\n+|(?<=[.!?])\s+")


def _squash(token: str) -> str:
    return token.replace("-", "")


def _is_model_token(token: str) -> bool:
    """Strong model-number shape: letters+digits (e.g. wh-1000xm5, e6510), not a unit like 16gb."""
    squashed = _squash(token)
    if len(squashed) < 4 or _UNIT_TOKEN_RE.match(squashed):
        return False
    return any(c.isdigit() for c in squashed) and any(c.isalpha() for c in squashed)


def _expand_tokens(text: str) -> set[str]:
    """Token set incl. hyphen-free forms, hyphen parts, and number+unit merges ('16', 'gb' -> '16gb')."""
    tokens = tokenize(normalize_text(text))
    out: set[str] = set()
    for idx, tok in enumerate(tokens):
        out.add(tok)
        out.add(_squash(tok))
        out.update(tok.split("-"))
        lead = _LEADING_NUMBER_RE.match(tok)
        if lead:  # '120hz' -> '120', '3103fdw' -> '3103'
            out.add(lead.group(0))
        if tok.isdigit() and idx + 1 < len(tokens) and tokens[idx + 1] in _UNIT_WORDS:
            out.add(tok + tokens[idx + 1])
    return out


def _extract_prices(text: str) -> list[float]:
    prices: list[float] = []
    for pattern in (_PRICE_PREFIX_RE, _PRICE_SUFFIX_RE):
        for match in pattern.finditer(text):
            value = _valid_number(match.group(1).rstrip(",").replace(",", ""))
            if value is not None:
                prices.append(value)
    return prices


def _price_matches(price: float, candidates: list[float]) -> bool:
    return any(abs(price - c) <= max(PRICE_TOLERANCE_ABS, PRICE_TOLERANCE_REL * c) for c in candidates)


class _ProductView:
    """Pre-tokenized view of a retrieved product used by grounding checks."""

    def __init__(self, product: dict[str, Any], index: int) -> None:
        self.index = index
        self.product_id = str(product.get("product_id") or "")
        self.brand = str(product.get("brand") or "").strip().lower()
        self.price = _valid_number(product.get("price"))
        title = str(product.get("title") or "")
        self.title_tokens = preprocess_tokens(title, keep_intent_words=False)
        self.title_joined = " ".join(self.title_tokens)
        self.identity_tokens = _expand_tokens(f"{title} {self.brand} {self.product_id}")
        specs = product.get("specs")
        spec_text = " ".join(f"{k} {v}" for k, v in specs.items()) if isinstance(specs, dict) else ""
        features = product.get("features")
        feature_text = " ".join(map(str, features)) if isinstance(features, (list, tuple)) else str(features or "")
        body = f"{product.get('category') or ''} {product.get('description') or ''} {spec_text} {feature_text}"
        self.all_tokens = self.identity_tokens | _expand_tokens(body)
        # Dollar amounts quoted in the product's own text (e.g. "OFF-$10", "Old price: $349") are known facts
        self.known_prices = ([self.price] if self.price is not None else []) + _extract_prices(f"{title} {body}")

    def is_cited(self, text: str, text_tokens: set[str], joined_tokens: str) -> bool:
        """True when text references this product by id, full title, model code, or its leading words."""
        if self.product_id and self.product_id.lower() in text.lower():
            return True
        if not self.title_tokens:
            return False
        if f" {self.title_joined} " in joined_tokens:
            return True
        if any(_is_model_token(t) and _squash(t) in text_tokens for t in self.title_tokens):
            return True
        head = [_squash(t) for t in self.title_tokens[:2]]
        return len(head) == 2 and all(t in text_tokens for t in head)


def _brand_mentions(text: str, brands: frozenset[str]) -> list[tuple[str, list[str]]]:
    """Find 'Brand Name Tokens' runs, e.g. ('Sony', ['WH-1000XM5']) from 'Sony WH-1000XM5 headphones'."""
    alt = "|".join(re.escape(b) for b in sorted(brands, key=len, reverse=True))
    # Name tokens must contain an uppercase letter or digit, so lowercase prose ends the mention
    pattern = re.compile(rf"\b(?i:{alt})\b(?:[ ]+(?=[A-Za-z0-9-]*[A-Z0-9])[A-Za-z0-9-]+){{0,{MAX_MENTION_NAME_TOKENS}}}")
    mentions: list[tuple[str, list[str]]] = []
    for match in pattern.finditer(text):
        words = match.group(0).split()
        mentions.append((words[0], words[1:]))
    return mentions


def _mention_supported(
    brand: str, name_tokens: list[str], views: list[_ProductView], query_tokens: set[str]
) -> bool:
    brand_low = brand.lower()
    name = [_squash(t.lower()) for t in name_tokens]
    name = [t for t in name if t and t not in config.BASE_STOPWORDS]
    if name and name[0] in _PLATFORM_WORDS:
        return True  # "Apple iOS", "Google Play": platform names, not products
    if not name:
        return brand_low in query_tokens or any(brand_low in v.identity_tokens for v in views)
    for view in views:
        if brand_low not in view.identity_tokens:
            continue
        numeric = [t for t in name if t.isdigit()]
        alnum_models = [t for t in name if any(c.isdigit() for c in t) and not t.isdigit()]
        hits = sum(1 for t in name if t in view.all_tokens)
        if (
            all(t in view.identity_tokens for t in numeric)
            and all(t in view.all_tokens for t in alnum_models)
            and hits / len(name) >= 0.5
        ):
            return True
    return False


def analyze_grounding(
    answer: str,
    retrieved_products: list[dict[str, Any]],
    query: str = "",
    known_brands: frozenset[str] = KNOWN_BRANDS,
) -> dict[str, Any]:
    """Verify an answer against the retrieved products and return a structured detail payload.

    Checks that (1) at least one retrieved product is referenced, (2) every referenced product id,
    `[n]` index, brand+model mention and model code belongs to the retrieved set (or the query),
    and (3) every dollar amount matches the price of the product cited in the same sentence
    (or any retrieved product / query price when no product is cited there).
    """
    detail: dict[str, Any] = {
        "grounded": False,
        "cited_product_ids": [],
        "unsupported_prices": [],
        "unsupported_products": [],
        "reason": "ok",
    }
    if not answer or not answer.strip():
        detail["reason"] = "empty_answer"
        return detail
    if not retrieved_products:
        detail["reason"] = "no_products"
        return detail

    views = [_ProductView(prod, idx) for idx, prod in enumerate(retrieved_products, start=1)]
    retrieved_ids = {v.product_id.lower() for v in views}
    query_tokens = _expand_tokens(query)
    unsupported: list[str] = []

    # Explicit references: product ids and [n] context indices
    cited: dict[str, None] = {}
    for raw_id in _PRODUCT_ID_RE.findall(answer):
        pid = raw_id.rstrip(".-_")
        if pid.lower() in retrieved_ids:
            cited[next(v.product_id for v in views if v.product_id.lower() == pid.lower())] = None
        elif pid not in unsupported:
            unsupported.append(pid)
    for ref in _INDEX_REF_RE.findall(answer):
        number = int(ref)
        if 1 <= number <= len(views):
            cited[views[number - 1].product_id] = None
        elif f"[{number}]" not in unsupported:
            unsupported.append(f"[{number}]")

    # Brand + model mentions and standalone model codes must exist in retrieved context
    scan_text = _PRODUCT_ID_RE.sub(" ", answer)
    context_tokens = set().union(*(v.all_tokens for v in views)) | query_tokens
    brands = known_brands | {v.brand for v in views if v.brand not in {"", "unknown", "other"}}
    flagged_models: list[str] = []
    for token in dict.fromkeys(tokenize(normalize_text(scan_text))):
        if _is_model_token(token) and _squash(token) not in context_tokens:
            flagged_models.append(token)
    for prefix, number in _SERIES_NUMBER_RE.findall(scan_text):
        if number not in context_tokens and f"{prefix} {number}" not in unsupported:
            unsupported.append(f"{prefix} {number}")
    for brand, name_tokens in _brand_mentions(scan_text, brands):
        mention = " ".join([brand, *name_tokens])
        if any(m in _squash(mention.lower()) for m in map(_squash, flagged_models)):
            continue  # already reported via its model code
        if not _mention_supported(brand, name_tokens, views, query_tokens) and mention not in unsupported:
            unsupported.append(mention)
    unsupported.extend(m.upper() if "-" in m else m for m in flagged_models if m not in unsupported)

    # Cited products (whole answer) and price verification (per sentence)
    answer_tokens = preprocess_tokens(answer, keep_intent_words=False)
    answer_token_set = {_squash(t) for t in answer_tokens} | {_squash(t) for t in tokenize(normalize_text(answer))}
    joined = f" {' '.join(answer_tokens)} "
    for view in views:
        if view.is_cited(answer, answer_token_set, joined):
            cited[view.product_id] = None

    all_prices = [p for v in views for p in v.known_prices] + _extract_prices(query)
    bad_prices: list[float] = []
    for sentence in _SENTENCE_SPLIT_RE.split(answer):
        prices = _extract_prices(sentence)
        if not prices:
            continue
        s_tokens = preprocess_tokens(sentence, keep_intent_words=False)
        s_token_set = {_squash(t) for t in s_tokens} | {_squash(t) for t in tokenize(normalize_text(sentence))}
        s_joined = f" {' '.join(s_tokens)} "
        local = [p for v in views if v.is_cited(sentence, s_token_set, s_joined) for p in v.known_prices]
        allowed = local + _extract_prices(query) if local else all_prices
        bad_prices.extend(p for p in prices if not _price_matches(p, allowed) and p not in bad_prices)

    detail["cited_product_ids"] = list(cited)
    detail["unsupported_prices"] = bad_prices
    detail["unsupported_products"] = unsupported
    if bad_prices:
        detail["reason"] = "unsupported_price"
    elif unsupported:
        detail["reason"] = "unsupported_product"
    elif not cited:
        detail["reason"] = "no_product_cited"
    detail["grounded"] = detail["reason"] == "ok"
    return detail


def check_grounding(answer: str, retrieved_products: list[dict[str, Any]], query: str = "") -> bool:
    """Boolean form of `analyze_grounding`: True only for answers fully supported by retrieved products."""
    return bool(analyze_grounding(answer, retrieved_products, query=query)["grounded"])


def _select_llm_client(provider: str | None = None) -> BaseLLMClient:
    selected = (provider or config.LLM_PROVIDER or "fallback").lower()
    if selected == "openai" and config.OPENAI_API_KEY:
        return OpenAIClient()
    if selected == "ollama" and config.OLLAMA_HOST:
        return OllamaClient()
    if selected != "fallback":
        logger.warning("LLM provider '%s' is not configured; using the grounded extractive fallback.", selected)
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
    history: list[dict[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Retrieve grounded products using hybrid search + inferred category/budget constraints.

    Follow-up questions are first condensed with `history` so they keep the prior topic.
    """
    query = condense_query(query, history)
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


def _json_safe(value: Any) -> Any:
    """Replace NaN/Infinity (invalid JSON) with None, recursively."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def format_sse(event: dict[str, Any]) -> str:
    """Serialize a stream event ({'event', 'data'}) into a Server-Sent Events frame."""
    body = json.dumps(_json_safe(event["data"]), ensure_ascii=False, default=str)
    return f"event: {event['event']}\ndata: {body}\n\n"


def _prepare_rag(
    query: str,
    history: list[dict[str, str]] | None,
    top_k: int,
    retriever: ProductRetriever | None,
) -> tuple[list[dict[str, Any]], str]:
    active_retriever = retriever or get_retriever()
    products = _retrieve_for_rag(query=query, retriever=active_retriever, top_k=top_k, history=history)
    return products, format_product_context(products)


def _final_fields(
    answer: str, products: list[dict[str, Any]], query: str, client: BaseLLMClient
) -> dict[str, Any]:
    grounding = analyze_grounding(answer, products, query=query)
    return {
        "answer": answer,
        "grounded": grounding["grounded"],
        "grounding": grounding,
        "used_fallback": isinstance(client, GroundedFallbackClient),
        "provider": client.provider,
    }


async def generate_answer(
    query: str,
    history: list[dict[str, str]] | None = None,
    top_k: int = config.RAG_TOP_K,
    retriever: ProductRetriever | None = None,
    llm_client: BaseLLMClient | None = None,
) -> dict[str, Any]:
    """Module contract: returns {'answer', 'retrieved_products', 'grounded', 'grounding': {...},
    'used_fallback': bool, 'provider': str}."""
    products, context = _prepare_rag(query, history, top_k, retriever)

    client = llm_client or _select_llm_client()
    try:
        answer = await client.generate(query=query, context=context, history=history)
        if not answer.strip():
            raise ValueError("LLM returned an empty answer")
    except Exception as exc:
        if isinstance(client, GroundedFallbackClient):
            raise
        logger.warning(
            "LLM provider '%s' failed (%s); falling back to grounded extractive summary.", client.provider, exc
        )
        client = GroundedFallbackClient()
        answer = await client.generate(query=query, context=context, history=history)

    return {"retrieved_products": products, **_final_fields(answer, products, query, client)}


async def generate_answer_stream(
    query: str,
    history: list[dict[str, str]] | None = None,
    top_k: int = config.RAG_TOP_K,
    retriever: ProductRetriever | None = None,
    llm_client: BaseLLMClient | None = None,
) -> AsyncIterator[dict[str, Any]]:
    """Stream a grounded answer as events: `sources`, then `token`*, then `done`.

    If the LLM fails (even mid-stream) a `fallback` event is emitted - clients must discard any
    text received so far - followed by the extractive fallback answer as `token` events.
    Each event is {'event': str, 'data': dict}; use `format_sse()` to serialize for HTTP.
    """
    products, context = _prepare_rag(query, history, top_k, retriever)
    yield {"event": "sources", "data": {"retrieved_products": products}}

    client = llm_client or _select_llm_client()
    parts: list[str] = []
    try:
        async for chunk in client.generate_stream(query=query, context=context, history=history):
            parts.append(chunk)
            yield {"event": "token", "data": {"token": chunk}}
        if not "".join(parts).strip():
            raise ValueError("LLM returned an empty answer")
    except Exception as exc:
        if isinstance(client, GroundedFallbackClient):
            raise
        logger.warning(
            "LLM provider '%s' failed while streaming (%s); falling back to grounded extractive summary.",
            client.provider,
            exc,
        )
        failed_provider = client.provider
        client = GroundedFallbackClient()
        parts = []
        yield {"event": "fallback", "data": {"reason": "llm_error", "failed_provider": failed_provider}}
        async for chunk in client.generate_stream(query=query, context=context, history=history):
            parts.append(chunk)
            yield {"event": "token", "data": {"token": chunk}}

    yield {"event": "done", "data": _final_fields("".join(parts).strip(), products, query, client)}
    answer = normalize_markdown_answer(answer)
    grounded = check_grounding(answer, retrieved_products)
    return {
        "answer": answer,
        "retrieved_products": retrieved_products,
        "grounded": grounded,
    }
