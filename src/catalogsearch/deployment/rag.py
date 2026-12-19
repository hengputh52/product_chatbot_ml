"""Grounded RAG pipeline for informational electronics queries."""

from __future__ import annotations

from abc import ABC, abstractmethod
import asyncio
from collections import Counter
from collections.abc import AsyncIterator
import json
import logging
import math
import re
from typing import Any
from urllib.parse import urlparse

import httpx
from rapidfuzz.distance import DamerauLevenshtein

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
    "For casual greetings, thanks, compliments, or any non-shopping conversation (e.g., "
    "'hi', 'thanks', 'i love you', 'i miss you', 'i need you'), respond briefly and warmly "
    "without recommending or listing any products. "
    "If the user's message is incomplete or too short to know what they want (e.g., 'show me', "
    "'find', 'i want', or a partial word), politely ask them to type a more complete word or "
    "sentence specifying the product, category, brand, or budget they need, and do not list "
    "or repeat any products. "
    "Only recommend products from the context that genuinely match what the user asked for. "
    "Never recommend unrelated device categories or accessories (for example, do not recommend "
    "TV headphones when asked for a TV, or laptops when asked for a TV). Recommend only as "
    "many products as are truly relevant—fewer than 5 is completely fine, and recommend none "
    "if nothing in the context fits. "
    "Use the Specs and Features lines to answer technical questions. If a spec or feature "
    "is marked 'not listed in catalog' or is absent, say it is not listed in the catalog; "
    "never guess it, and never invent specifications or products not in the context. "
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

_TABLE_SEPARATOR_CELL_RE = re.compile(r"^:?-{1,}:?$")
_FALLBACK_HEADER_RE = re.compile(
    r"^\[(\d+)\]\s+(.+?)\s*\|\s*ID:\s*(.+?)\s*\|\s*Brand:\s*(.+?)\s*\|\s*"
    r"Category:\s*(.+?)\s*\|\s*Price:\s*(.+?)\s*\|\s*Rating:\s*(.+)$"
)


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


_GROQ_FALLBACK_MODELS: tuple[str, ...] = (
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
)
_GROQ_NON_CHAT_MODEL_RE = re.compile(
    r"(?:whisper|tts|orpheus|playai|guard|safeguard|embed|rerank|moderation|audio|speech|vision-preview)",
    re.IGNORECASE,
)
# Process-local cache: (base_url, configured_model) -> working fallback model after a 404.
# Only used with the real shared HTTP pool so unit tests with injected clients remain isolated.
_MODEL_FALLBACK_CACHE: dict[tuple[str, str], str] = {}


def _clean_env_value(value: str) -> str:
    cleaned = value.strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ("'", '"'):
        cleaned = cleaned[1:-1].strip()
    return cleaned


def _normalize_openai_base_url(base_url: str) -> str:
    cleaned = _clean_env_value(base_url).rstrip("/")
    if cleaned.lower().endswith("/chat/completions"):
        cleaned = cleaned[: -len("/chat/completions")].rstrip("/")
    return cleaned


def _is_groq_base_url(base_url: str) -> bool:
    host = (urlparse(base_url).hostname or "").lower()
    return host == "api.groq.com" or host.endswith(".groq.com")


def _extract_error_detail(resp: httpx.Response) -> str:
    try:
        payload = resp.json()
    except Exception:
        text = (resp.text or "").strip().replace("\n", " ")
        return text[:240]
    if isinstance(payload, dict):
        err = payload.get("error")
        if isinstance(err, dict):
            msg = str(err.get("message") or "").strip()
            code = str(err.get("code") or err.get("type") or "").strip()
            if msg and code and code not in msg:
                return f"{code}: {msg}"[:240]
            if msg:
                return msg[:240]
        elif err:
            return str(err).strip()[:240]
        if payload.get("message"):
            return str(payload["message"]).strip()[:240]
    return ""


def _raise_http_error(resp: httpx.Response, model: str) -> None:
    detail = _extract_error_detail(resp)
    reason = f"HTTP {resp.status_code} for model '{model}' at '{resp.request.url}'"
    if detail:
        reason = f"{reason} ({detail})"
    raise httpx.HTTPStatusError(reason, request=resp.request, response=resp)


class OpenAIClient(_HttpLLMClient):
    """Async OpenAI-compatible Chat Completions client via httpx (OpenAI, Groq, Gemini, etc.)."""

    provider = "openai"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
        http_client: httpx.AsyncClient | None = None,
        fallback_models: tuple[str, ...] | list[str] | None = None,
    ) -> None:
        super().__init__(
            timeout=config.LLM_TIMEOUT_SECONDS if timeout is None else timeout,
            http_client=http_client,
        )
        self.api_key = _clean_env_value(config.OPENAI_API_KEY if api_key is None else api_key)
        self.base_url = _normalize_openai_base_url(
            config.OPENAI_BASE_URL if base_url is None else base_url
        )
        raw_model = _clean_env_value(config.OPENAI_MODEL if model is None else model)
        self.model = raw_model or (
            _GROQ_FALLBACK_MODELS[0] if _is_groq_base_url(self.base_url) else "gpt-4o-mini"
        )
        raw_fallbacks = config.OPENAI_FALLBACK_MODELS if fallback_models is None else fallback_models
        self.fallback_models = tuple(
            cleaned for item in raw_fallbacks if (cleaned := _clean_env_value(str(item)))
        )

    def _candidate_models(self) -> list[str]:
        ordered: list[str] = []
        if self._injected_client is None:
            cached = _MODEL_FALLBACK_CACHE.get((self.base_url, self.model))
            if cached:
                ordered.append(cached)
        ordered.append(self.model)
        ordered.extend(self.fallback_models)
        if _is_groq_base_url(self.base_url):
            ordered.extend(_GROQ_FALLBACK_MODELS)
        return list(dict.fromkeys(m for m in ordered if m))

    def _remember_working_model(self, working_model: str) -> None:
        if self._injected_client is None:
            cache_key = (self.base_url, self.model)
            if working_model != self.model:
                _MODEL_FALLBACK_CACHE[cache_key] = working_model
            else:
                _MODEL_FALLBACK_CACHE.pop(cache_key, None)

    async def _discover_groq_chat_models(self, exclude: set[str]) -> list[str]:
        """Query Groq's /models endpoint if configured/default models return 404."""
        headers = {"Authorization": f"Bearer {self.api_key}"}
        try:
            resp = await self._http().get(
                f"{self.base_url}/models",
                headers=headers,
                timeout=min(self.timeout, 5.0),
            )
            if resp.status_code != 200:
                return []
            data = resp.json().get("data") or []
        except Exception as exc:
            logger.debug("Groq model discovery failed: %s", exc)
            return []

        candidates: list[str] = []
        for item in data:
            if not isinstance(item, dict) or item.get("active") is False:
                continue
            model_id = str(item.get("id") or "").strip()
            if not model_id or model_id in exclude or _GROQ_NON_CHAT_MODEL_RE.search(model_id):
                continue
            candidates.append(model_id)

        def _priority(mid: str) -> tuple[int, str]:
            low = mid.lower()
            if "gpt-oss-20b" in low:
                return (0, mid)
            if "gpt-oss-120b" in low:
                return (1, mid)
            if "llama" in low and "instant" in low:
                return (2, mid)
            if "llama" in low:
                return (3, mid)
            if "qwen" in low:
                return (4, mid)
            return (5, mid)

        candidates.sort(key=_priority)
        return candidates[:2]

    def _request(
        self,
        query: str,
        context: str,
        history: list[dict[str, str]] | None,
        stream: bool,
        model: str | None = None,
    ) -> dict[str, Any]:
        active_model = model or self.model
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload: dict[str, Any] = {
            "model": active_model,
            "messages": _build_messages(query, context, history),
            "temperature": 0.2,
        }
        if _is_groq_base_url(self.base_url) and active_model.lower().startswith("openai/gpt-oss-"):
            payload["reasoning_effort"] = "low"
        if stream:
            payload["stream"] = True
        return {"url": f"{self.base_url}/chat/completions", "headers": headers, "json": payload}

    async def generate(
        self,
        query: str,
        context: str,
        history: list[dict[str, str]] | None = None,
    ) -> str:
        candidates = self._candidate_models()
        tried: set[str] = set()
        discovered = False
        idx = 0
        while idx < len(candidates):
            model = candidates[idx]
            idx += 1
            if model in tried:
                continue
            tried.add(model)
            resp = await self._http().post(
                **self._request(query, context, history, stream=False, model=model),
                timeout=self.timeout,
            )
            if resp.status_code == 404:
                if idx >= len(candidates) and not discovered and _is_groq_base_url(self.base_url):
                    discovered = True
                    candidates.extend(await self._discover_groq_chat_models(exclude=tried))
                if idx < len(candidates):
                    logger.warning(
                        "LLM model '%s' returned 404 (%s); retrying with fallback model '%s'.",
                        model,
                        _extract_error_detail(resp) or "not found",
                        candidates[idx],
                    )
                    continue
            if resp.status_code >= 400:
                _raise_http_error(resp, model)
            self._remember_working_model(model)
            content = resp.json()["choices"][0]["message"].get("content") or ""
            return str(content).strip()
        raise RuntimeError("No LLM candidate models available")

    async def generate_stream(
        self,
        query: str,
        context: str,
        history: list[dict[str, str]] | None = None,
    ) -> AsyncIterator[str]:
        candidates = self._candidate_models()
        tried: set[str] = set()
        discovered = False
        idx = 0
        while idx < len(candidates):
            model = candidates[idx]
            idx += 1
            if model in tried:
                continue
            tried.add(model)
            request = self._request(query, context, history, stream=True, model=model)
            retry_404_detail: str | None = None
            failed_resp: httpx.Response | None = None
            async with self._http().stream("POST", timeout=self.timeout, **request) as resp:
                if resp.status_code == 404:
                    await resp.aread()
                    retry_404_detail = _extract_error_detail(resp) or "not found"
                    failed_resp = resp
                elif resp.status_code >= 400:
                    await resp.aread()
                    _raise_http_error(resp, model)
                else:
                    self._remember_working_model(model)
                    async for line in resp.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        try:
                            choices = json.loads(data).get("choices") or []
                            delta = (choices[0].get("delta") or {}).get("content") if choices else None
                        except (json.JSONDecodeError, KeyError, IndexError, TypeError, AttributeError):
                            continue
                        if delta:
                            yield str(delta)
                    return
            if retry_404_detail is not None and failed_resp is not None:
                if idx >= len(candidates) and not discovered and _is_groq_base_url(self.base_url):
                    discovered = True
                    candidates.extend(await self._discover_groq_chat_models(exclude=tried))
                if idx < len(candidates):
                    logger.warning(
                        "LLM model '%s' returned 404 while streaming (%s); retrying with fallback model '%s'.",
                        model,
                        retry_404_detail,
                        candidates[idx],
                    )
                    continue
                _raise_http_error(failed_resp, model)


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
            turn_kind = classify_chat_turn(query, history)
            if turn_kind == "incomplete":
                return _incomplete_fallback_reply()
            if turn_kind == "non_product":
                return _conversational_fallback_reply(query)
            return (
                f"I could not find matching products in the catalog to answer '{query}'. "
                "Try broadening your query or specifying a category (phone, laptop, PC, TV, headphones, charger, power bank)."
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
    r"^\d+(?:gb|tb|mb|kb|w|kw|wh|mah|hz|khz|mhz|ghz|mm|cm|m|ft|lb|lbs|oz|db|nits?|fps|rpm|ppi|"
    r"v|a|ah|mp|nm|k|g|h|hr|hrs|ms|x|px|p|in|inch|inches|st|nd|rd|th|e)?$"
)
_RESOLUTION_TOKEN_RE = re.compile(r"^\d+x\d+$")
_GENERIC_TECH_ALNUM_TOKENS: frozenset[str] = frozenset(
    {
        "2in1", "3in1", "4in1", "5in1", "6in1", "7in1", "8in1", "11in1",
        "ddr3", "ddr4", "ddr5", "lpddr4", "lpddr4x", "lpddr5", "lpddr5x",
        "pcie3", "pcie4", "pcie5", "usb2", "usb3", "usb4",
        "hdmi1", "hdmi2", "wifi5", "wifi6", "wifi6e", "wifi7",
        "bt5", "win10", "win11", "gen1", "gen2", "gen3", "gen4", "gen5",
        "hdr10", "ipx4", "ipx5", "ipx7", "ipx8", "ip65", "ip67", "ip68",
        "cat5", "cat6", "cat7", "cat8",
    }
)
_GENERIC_TITLE_WORDS: frozenset[str] = frozenset(
    {
        "laptop", "laptops", "notebook", "notebooks", "computer", "computers", "pc", "pcs", "desktop", "desktops",
        "phone", "phones", "smartphone", "smartphones", "mobile", "cellphone",
        "tv", "tvs", "television", "televisions", "hdtv", "hdtvs", "display", "screen", "monitor", "monitors",
        "headphone", "headphones", "earbud", "earbuds", "earphone", "earphones", "headset", "headsets",
        "charger", "chargers", "adapter", "adapters", "cable", "cables", "power", "bank", "powerbank",
        "tablet", "tablets", "smartwatch", "watch", "printer", "printers", "speaker", "speakers",
        "case", "cover", "stand", "mount", "keyboard", "mouse", "accessory", "accessories",
        "wireless", "bluetooth", "wired", "smart", "android", "google", "led", "oled", "qled", "lcd",
        "hd", "uhd", "fhd", "4k", "8k", "2k", "full", "ready", "flat", "curved", "slim", "thin",
        "portable", "fast", "quick", "super", "compact", "lightweight", "heavy", "high", "low",
        "budget", "cheap", "best", "top", "new", "newest", "latest", "renewed", "refurbished", "unlocked",
        "series", "class", "model", "edition", "version", "inch", "inches", "cm", "mm", "diag",
        "black", "white", "silver", "grey", "gray", "blue", "red", "green", "gold", "pink", "purple",
        "dark", "light", "space", "midnight", "starlight", "titanium", "graphite", "phantom", "ceramic",
        "built", "builtin", "compatible", "support", "dual", "triple", "channel", "mode", "audio", "video",
        "gaming", "business", "student", "home", "office", "core",
        "chromecast", "airplay", "smartcast", "mirroring", "casting", "alexa", "assistant", "dolby",
        "vision", "atmos", "hdr", "hdmi", "usb", "wifi", "remote", "voice", "streaming", "channels",
        "bundle", "ties", "microfiber", "free", "frameless", "bezelless", "bezel",
    }
)
_PRIMARY_TITLE_SPLIT_RE = re.compile(r"\b(?:with|includes?|bundle|compatible|for|plus|free)\b|\s\+\s", re.IGNORECASE)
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
    """Strong model-number shape: letters+digits (e.g. wh-1000xm5, e6510), not a unit or generic spec."""
    squashed = _squash(token)
    if (
        len(squashed) < 4
        or _UNIT_TOKEN_RE.match(squashed)
        or _RESOLUTION_TOKEN_RE.match(squashed)
        or squashed in _GENERIC_TECH_ALNUM_TOKENS
    ):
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
        if tok.isdigit() and idx + 1 < len(tokens):
            nxt = tokens[idx + 1]
            if nxt in _UNIT_WORDS:
                out.add(tok + nxt)
            elif nxt == "inches":
                out.add(tok + "inch")
                out.add(tok + "inches")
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


def _is_year_token(token: str) -> bool:
    return token.isdigit() and len(token) == 4 and token.startswith(("19", "20"))


class _ProductView:
    """Pre-tokenized view of a retrieved product used by grounding and alignment checks."""

    def __init__(self, product: dict[str, Any], index: int) -> None:
        self.index = index
        self.product = product
        self.product_id = str(product.get("product_id") or "")
        self.brand = str(product.get("brand") or "").strip().lower()
        self.price = _valid_number(product.get("price"))
        title = str(product.get("title") or "")
        self.title_tokens = preprocess_tokens(title, keep_intent_words=False)
        self.squashed_title_tokens = [_squash(t) for t in self.title_tokens]
        self.title_token_set = set(self.squashed_title_tokens)
        self.title_joined = " ".join(self.title_tokens)
        self.model_tokens = {t for t in self.squashed_title_tokens if _is_model_token(t)}
        self.anchor_brand = (
            self.brand
            if self.brand not in {"", "unknown", "other"}
            else next((t for t in self.squashed_title_tokens if not _is_year_token(t)), "")
        )
        primary_title = _PRIMARY_TITLE_SPLIT_RE.split(title, maxsplit=1)[0]
        primary_tokens = {_squash(t) for t in preprocess_tokens(primary_title, keep_intent_words=False)}
        self.brand_aliases = ({self.anchor_brand} if self.anchor_brand else set()) | (primary_tokens & KNOWN_BRANDS)
        self.specific_title_tokens = {
            t
            for t in self.squashed_title_tokens
            if t != self.anchor_brand and t not in _GENERIC_TITLE_WORDS and not _is_year_token(t)
        }
        self.identity_tokens = _expand_tokens(f"{title} {self.brand} {self.product_id}")
        specs = product.get("specs")
        spec_text = " ".join(f"{k} {v}" for k, v in specs.items()) if isinstance(specs, dict) else ""
        features = product.get("features")
        feature_text = " ".join(map(str, features)) if isinstance(features, (list, tuple)) else str(features or "")
        body = f"{product.get('category') or ''} {product.get('description') or ''} {spec_text} {feature_text}"
        self.all_tokens = self.identity_tokens | _expand_tokens(body)
        # Dollar amounts quoted in the product's own text (e.g. "OFF-$10", "Old price: $349") are known facts
        self.known_prices = ([self.price] if self.price is not None else []) + _extract_prices(f"{title} {body}")

    def is_cited(
        self,
        text: str,
        text_tokens: set[str],
        joined_tokens: str,
        *,
        unique_models: set[str] | None = None,
    ) -> bool:
        """True when text unambiguously references this product by id, title, model code, or distinctive head."""
        if self.product_id and self.product_id.lower() in text.lower():
            return True
        if not self.title_tokens:
            return False
        if len(self.title_tokens) >= 2 and f" {self.title_joined} " in joined_tokens:
            return True
        model_pool = self.model_tokens & unique_models if unique_models is not None else self.model_tokens
        if any(t in text_tokens for t in model_pool):
            return True
        # Leading distinctive tokens (excluding generic brand+category pairs like "apple laptop")
        if self.anchor_brand and self.anchor_brand in text_tokens:
            if any(t in text_tokens for t in self.specific_title_tokens):
                head = [t for t in self.squashed_title_tokens[:3] if not _is_year_token(t)]
                if len(head) >= 2 and sum(1 for t in head if t in text_tokens) >= 2:
                    return True
        return False


def _match_views_in_segment(
    segment: str,
    views: list[_ProductView],
    unique_models: set[str],
    *,
    allow_price_match: bool = True,
) -> list[_ProductView]:
    """Match specific products mentioned in a single line/row/sentence, disambiguating siblings."""
    if not segment.strip() or not views:
        return []
    seg_tokens_list = preprocess_tokens(segment, keep_intent_words=False)
    seg_tokens = {_squash(t) for t in seg_tokens_list} | {_squash(t) for t in tokenize(normalize_text(segment))}
    seg_joined = f" {' '.join(seg_tokens_list)} "
    seg_prices = _extract_prices(segment) if allow_price_match else []

    explicit: list[_ProductView] = []
    explicit_ids: set[str] = set()
    for view in views:
        if (
            (view.product_id and view.product_id.lower() in segment.lower())
            or (len(view.title_tokens) >= 2 and f" {view.title_joined} " in seg_joined)
            or any(t in seg_tokens for t in (view.model_tokens & unique_models))
        ):
            explicit.append(view)
            explicit_ids.add(view.product_id)

    # Candidate soft matches (brand + specific title tokens or brand + exact price)
    candidates: list[dict[str, Any]] = []
    for view in views:
        if view.product_id in explicit_ids:
            continue
        brand_hit = bool(view.brand_aliases & seg_tokens)
        title_hits = seg_tokens & view.title_token_set
        specific_hits = seg_tokens & view.specific_title_tokens
        price_hit = bool(
            allow_price_match
            and seg_prices
            and view.price is not None
            and _price_matches(view.price, seg_prices)
        )
        # Require either price+title overlap OR brand/product-line+distinctive title token(s)
        if price_hit and ((brand_hit and len(title_hits) >= 2) or len(title_hits) >= 3):
            matched = True
        elif brand_hit and specific_hits and len(title_hits) >= 2:
            matched = True
        else:
            matched = False

        if matched:
            candidates.append(
                {
                    "view": view,
                    "price_hit": price_hit,
                    "specific_hits": specific_hits,
                    "title_hits": title_hits,
                }
            )

    # Disambiguate siblings (e.g. multiple MacBooks or multiple VW TVs): drop a candidate
    # if another matched view on this segment strictly dominates it with no unique evidence.
    all_matched_info = [
        {
            "view": v,
            "price_hit": bool(allow_price_match and seg_prices and v.price is not None and _price_matches(v.price, seg_prices)),
            "specific_hits": seg_tokens & v.specific_title_tokens,
            "title_hits": seg_tokens & v.title_token_set,
            "explicit": True,
        }
        for v in explicit
    ] + [{**c, "explicit": False} for c in candidates]

    kept: list[_ProductView] = list(explicit)
    for cand in candidates:
        c_view = cand["view"]
        c_spec = cand["specific_hits"]
        c_title = cand["title_hits"]
        c_price = cand["price_hit"]
        dominated = False
        for other in all_matched_info:
            o_view = other["view"]
            if o_view.product_id == c_view.product_id:
                continue
            # Only compare candidates that overlap on identity (same brand or shared tokens)
            same_family = (
                (c_view.anchor_brand and c_view.anchor_brand == o_view.anchor_brand)
                or bool(c_title & other["title_hits"])
            )
            if not same_family:
                continue
            unique_to_cand = c_spec - other["specific_hits"]
            # If the other product has an explicit/price match and cand has neither price match nor unique specific tokens
            if (other["explicit"] or other["price_hit"]) and not c_price and not unique_to_cand:
                dominated = True
                break
            # If the other product covers strictly more specific/title tokens and cand adds no unique specific token or price
            if (
                not c_price
                and not unique_to_cand
                and (
                    len(other["specific_hits"]) > len(c_spec)
                    or (len(other["specific_hits"]) == len(c_spec) and len(other["title_hits"]) > len(c_title))
                )
            ):
                dominated = True
                break
        if not dominated:
            kept.append(c_view)
    return kept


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

    # Cited products (per segment with sibling disambiguation) and price verification (per sentence)
    model_counts = Counter(t for v in views for t in v.model_tokens)
    unique_models = {t for t, count in model_counts.items() if count == 1}

    segments = [seg for seg in _SENTENCE_SPLIT_RE.split(answer) if seg.strip()]
    for seg in segments:
        for matched_view in _match_views_in_segment(seg, views, unique_models, allow_price_match=True):
            cited[matched_view.product_id] = None

    all_prices = [p for v in views for p in v.known_prices] + _extract_prices(query)
    bad_prices: list[float] = []
    for sentence in segments:
        prices = _extract_prices(sentence)
        if not prices:
            continue
        # Match products referenced in this sentence without using prices so fabricated prices get caught
        seg_cited = _match_views_in_segment(sentence, views, unique_models, allow_price_match=False)
        for ref in _INDEX_REF_RE.findall(sentence):
            number = int(ref)
            if 1 <= number <= len(views) and views[number - 1] not in seg_cited:
                seg_cited.append(views[number - 1])
        local = [p for v in seg_cited for p in v.known_prices]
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
RAG_MIN_RELATIVE_SCORE = 0.50

_SPEC_QUANTITY_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:gb|tb|mb|w|watts?|wh|mah|hz|khz|mhz|ghz|mp|inch(?:es)?|in|cm|mm|k|p|fps|nits?)\b",
    re.IGNORECASE,
)

# Positive electronics / shopping domain vocabulary (allowlist approach so arbitrary non-product
# chat like "i miss you", "i need you", "how's the weather" never triggers product retrieval).
_TECH_DOMAIN_RE = re.compile(
    r"\b(?:"
    r"ram|ssd|hdd|nvme|cpu|gpu|rtx|gtx|oled|qled|amoled|led|lcd|ips|mini[\s-]?led|micro[\s-]?led|"
    r"hdr\d*|4k|8k|2k|uhd|fhd|qhd|wqhd|1080p|720p|1440p|2160p|hz|mah|watt|watts|gan|pd|qc|"
    r"usb|usb[\s-]?c|type[\s-]?c|hdmi|displayport|vga|dvi|thunderbolt|ethernet|rj45|aux|jack|"
    r"bluetooth|wifi|wi[\s-]?fi|5g|4g|lte|nfc|gps|sim|esim|anc|enc|tws|ldac|aac|aptx|codec|"
    r"noise[\s-]?cancel(?:l?ing|lation)?|passive\s+isolation|soundbar|subwoofer|bass|dolby|atmos|"
    r"wireless|wired|waterproof|dustproof|ipx\d|ip\d\d|battery|batteries|charging|fast\s+charge|"
    r"magsafe|qi|solar|camera|cameras|megapixel|mp|lens|zoom|selfie|screen|screens|display|displays|"
    r"touchscreen|refresh\s+rate|resolution|brightness|nits|storage|memory|processor|processors|chip|chipset|"
    r"ryzen|celeron|pentium|snapdragon|exynos|dimensity|helio|bionic|graphics|audio|mic|microphone|"
    r"webcam|rgb|backlit|mechanical|ergonomic|optical|dpi|laser|inkjet|toner|router|modem|mesh|"
    r"hub|dock|docking|dongle|adapter|adapters|splitter|projector|console|handheld|e[\s-]?reader|"
    r"kindle|cast|casting|chromecast|airplay|smartcast|miracast|mirror|mirroring|android|ios|macos|"
    r"windows|linux|chromeos|roku|fire\s*tv|google\s*tv|alexa|siri|bixby|foldable|flip|2[\s-]?in[\s-]?1|"
    r"all[\s-]?in[\s-]?one|aio|tower|prebuilt|over[\s-]?ear|in[\s-]?ear|on[\s-]?ear|open[\s-]?ear|"
    r"bone\s+conduction|neckband|earhook|ear\s+hook|ear\s+tips?|smart\s+ring|fitness\s+tracker|"
    r"smart\s+home|smart\s+watch|smart\s+speaker|smart\s+tv|"
    r"specs?|specification|specifications|benchmark|fps|overclock|thermal|cooling|heatsink|psu|"
    r"motherboard|vram|ddr\d|pcie|sata|sd\s+card|microsd|flash\s+drive|thumb\s+drive|pendrive|"
    r"external\s+drive|hard\s+drive|hard\s+disk|power\s+supply|surge\s+protector|tripod|"
    r"gaming|coding|programming|video\s+editing|photo\s+editing|graphic\s+design|streaming|"
    r"electronics|device|devices|gadget|gadgets|hardware|catalog|inventory|warranty|"
    r"buds|watch|ipad|mac|pixel|galaxy|iphone|airpods|macbook|imac|thinkpad|ideapad|zenbook|vivobook|"
    r"chromebook|ultrabook|notebook|surface|xps|inspiron|latitude|alienware|predator|legion|pavilion|"
    r"spectre|omen|nitro|rog|tuf|bravia|walkman|quietcomfort|soundcore|jabra|sonos|marshall|skullcandy|"
    r"boat|realme|redmi|poco|oppo|vivo|oneplus|honor|nokia|motorola|moto|huawei|xiaomi|infinix|tecno|"
    r"itel|vizio|hisense|tcl|insignia|sceptre|sharp|toshiba|panasonic|philips|hitachi|rca|jvc|croma|"
    r"kodak|karbonn|skywall|sansui|iffalcon|akira|sunbrite|garmin|fitbit|amazfit|gopro|dji|canon|nikon|"
    r"epson|brother|hp|dell|asus|acer|lenovo|msi|gigabyte|razer|logitech|corsair|kingston|sandisk|"
    r"seagate|anker|ugreen|baseus|belkin|remax|tp[\s-]?link|netgear|linksys|sennheiser|beats|bose|jbl|"
    r"sony|lg|samsung|apple|google|microsoft|intel|amd|nvidia|nothing\s+(?:phone|ear)"
    r")\b",
    re.IGNORECASE,
)

_FUZZY_DOMAIN_TERMS: tuple[str, ...] = (
    "iphone", "galaxy", "pixel", "macbook", "laptop", "notebook", "chromebook",
    "thinkpad", "ideapad", "zenbook", "headphones", "earbuds", "earphones",
    "headset", "airpods", "smartphone", "charger", "powerbank", "smartwatch",
    "monitor", "speaker", "printer", "television", "keyboard", "samsung",
    "lenovo", "toshiba", "hisense", "logitech", "sennheiser", "bluetooth",
    "wireless", "chromecast", "tablet",
)
_FUZZY_EXCLUDE: frozenset[str] = frozenset(
    {"table", "tables", "painter", "pointer", "charge", "charged", "charges", "speak", "speaks", "print", "prints"}
)

_VALID_SHORT_PRODUCT_WORDS: frozenset[str] = frozenset(
    {
        "tv", "tvs", "pc", "pcs", "hp", "lg", "mi", "vw", "vu", "4k", "8k", "2k", "5g", "4g", "pd", "qc", "qi",
        "m1", "m2", "m3", "m4", "m5", "i3", "i5", "i7", "i9", "ssd", "hdd", "ram", "cpu", "gpu", "rtx", "gtx",
        "usb", "anc", "tws", "led", "lcd", "ips", "hdr", "aio", "nuc", "mac", "jbl", "msi", "tcl", "rca", "jvc",
        "rog", "tuf", "xps", "gan", "mic", "dac", "amp", "ups", "nas", "sim", "nfc", "gps", "dpi", "rgb", "psu",
        "aac", "tab", "pad", "hub", "box",
    }
)

_SHORT_CONVERSATIONAL_WORDS: frozenset[str] = frozenset(
    {
        "hi", "hey", "yo", "sup", "ok", "kk", "ty", "thx", "np", "yes", "yep", "yup",
        "no", "nah", "bye", "cya", "gn", "lol", "wow", "yay", "ily", "luv", "oh", "hmm",
    }
)

_EXPLICIT_CONVERSATIONAL_RE = re.compile(
    r"^(?:"
    r"(?:hi|hello|hey|hiya|yo|howdy|greetings|sup)(?:\s+(?:there|assistant|bot|friend|buddy|everyone|all|my\s+friend))?|"
    r"good\s+(?:morning|afternoon|evening|night)(?:\s+(?:my\s+friend|friend|everyone|all|assistant|bot))?|"
    r"what(?:'s|s|\s+is)\s+up|"
    r"(?:many\s+|big\s+)?(?:thanks|thank\s+you|thank\s+u|thx|ty|tysm)(?:\s+.*)?|"
    r"(?:i\s+)?(?:really\s+)?appreciate\s+(?:it|that|you).*|much\s+appreciated|cheers|"
    r"(?:i\s+)?(?:really\s+|so\s+)?(?:love|luv|like|miss|need|hate|adore)\s+(?:you|u)(?:\s+.*)?|ily|"
    r"(?:do\s+you\s+)?(?:love|like|miss|need|remember|know)\s+me(?:\s+.*)?|"
    r"(?:you(?:'re|\s+are)\s+)(?:the\s+best|awesome|amazing|great|wonderful|helpful|sweet|cool|nice|smart|cute|funny|brilliant|fantastic|my\s+.*)|"
    r"(?:good|great|nice|awesome)\s+(?:job|work|bot|assistant)|well\s+done|"
    r"(?:ok|okay|k|kk|alright|all\s+right|got\s+it|understood|i\s+see|makes\s+sense|sounds\s+good|noted|"
    r"cool|nice|awesome|great|perfect|wonderful|sure|yes|yeah|yep|yup|no|nope|nah|sorry|excuse\s+me|"
    r"no\s+problem|np|no\s+worries|you(?:'re|\s+are)\s+welcome|my\s+pleasure|never\s*mind|forget\s+it|"
    r"nothing(?:\s+much)?|haha+|hehe+|lol|lmao|rofl|xd|wow|whoa|oh|hmm+|yay)|"
    r"(?:bye|goodbye|good\s+bye|see\s+you|see\s+ya|cya|later|take\s+care|goodnight|gn)(?:\s+.*)?|"
    r"have\s+a\s+(?:good|nice|great|wonderful)\s+(?:day|night|evening|one|weekend)|"
    r"nice\s+to\s+meet\s+you|happy\s+birthday|good\s+luck|"
    r"(?:how\s+about|and)\s+(?:you|u)|"
    r"how\s+(?:are\s+you|is\s+it\s+going|are\s+things|is\s+your\s+day|old\s+are\s+you).*|"
    r"how(?:'s|s)\s+(?:it\s+going|your\s+day).*|"
    r"who\s+(?:are\s+you|made\s+you|created\s+you)|what\s+(?:are\s+you|can\s+you\s+do)|"
    r"what(?:'s|s|\s+is)\s+your\s+name|are\s+you\s+(?:a\s+|an\s+|real|human|ai|bot|robot).*|"
    r"tell\s+me\s+a\s+(?:joke|story)|sing\s+a\s+song|help(?:\s+me)?|test(?:ing)?|ping"
    r")$",
    re.IGNORECASE,
)

# Command/question/article words that do not identify what product the user wants on their own.
_INCOMPLETE_FILLER_WORDS: frozenset[str] = frozenset(
    {
        "please", "pls", "plz", "hey", "hi", "hello", "can", "could", "would", "will", "should",
        "may", "might", "do", "does", "did", "is", "are", "am", "be", "you", "i", "im", "id",
        "me", "my", "we", "us", "to", "for", "of", "in", "on", "at", "from", "with", "about",
        "between", "a", "an", "the", "some", "any", "this", "that", "these", "those", "it",
        "and", "or", "but", "so", "then", "also", "just", "only", "very", "really",
        "show", "find", "search", "get", "give", "recommend", "suggest", "list", "tell",
        "explain", "compare", "buy", "purchase", "shop", "check", "pick", "choose", "see",
        "view", "browse", "look", "looking", "want", "need", "like", "trying", "help", "have",
        "sell", "what", "whats", "which", "who", "where", "when", "why", "how", "much", "many",
        "best", "top", "good", "great", "nice", "new", "vs", "versus",
        "product", "products", "item", "items", "thing", "things", "something", "anything",
        "stuff", "one", "ones", "option", "options",
    }
)

_REQUEST_STARTER_WORDS: frozenset[str] = frozenset(
    {
        "show", "find", "search", "get", "give", "recommend", "suggest", "list", "tell",
        "explain", "compare", "buy", "purchase", "shop", "pick", "choose", "browse", "look",
        "looking", "want", "need", "best", "top", "budget", "cheap", "cheapest", "affordable",
        "what", "whats", "which", "how", "where", "can", "could", "should", "do", "does",
        "please", "pls", "product", "products", "item", "items", "something", "anything",
    }
)

_REFINEMENT_WITH_HISTORY_RE = re.compile(
    r"\b(?:"
    r"cheaper|cheap|cheapest|budget|affordable|expensive|pricy|pricey|"
    r"lower|higher|bigger|larger|smaller|lighter|heavier|faster|slower|longer|newer|older|stronger|quieter|louder|brighter|sharper|thinner|slimmer|"
    r"alternatives?|instead|similar|different|another|other\s+(?:options?|ones?)|more\s+(?:options?|ones?)?|"
    r"next\s+one|first\s+one|second\s+one|third\s+one|last\s+one|cheaper\s+ones?|best\s+one|which\s+one|"
    r"compare\s+them|worth\s+it|pros\s+and\s+cons|tradeoffs?|difference(?:s)?|"
    r"price|cost|rating|reviews?|warranty|color|colors|colour|colours|black|white|silver|blue|red|grey|gray|gold|pink|green|"
    r"size|sizes|weight|dimensions?|available|in\s+stock|better"
    r")\b",
    re.IGNORECASE,
)

_GREETING_RE = re.compile(
    r"^\s*(?:hi|hello|hey|hiya|yo|howdy|greetings|sup|good\s+(?:morning|afternoon|evening)|what(?:'s|s|\s+is)\s+up)\b",
    re.IGNORECASE,
)


def _has_product_domain_signal(query: str) -> bool:
    """True when `query` carries an explicit electronics, brand, spec, model, or price signal."""
    constraints = extract_query_constraints(query)
    if (
        constraints["category"]
        or constraints["brand"]
        or constraints["max_price"] is not None
        or constraints["min_price"] is not None
    ):
        return True
    if _TECH_DOMAIN_RE.search(query) or _SPEC_QUANTITY_RE.search(query):
        return True
    tokens = tokenize(normalize_text(query))
    for idx, tok in enumerate(tokens):
        if _is_model_token(tok):
            return True
        if len(tok) >= 5 and tok not in _FUZZY_EXCLUDE:
            for term in _FUZZY_DOMAIN_TERMS:
                if abs(len(tok) - len(term)) <= 1 and DamerauLevenshtein.distance(tok, term) <= 1:
                    return True
        # Catch 2-word typos of compound device terms (e.g. "poweer bank" -> "powerbank")
        if idx + 1 < len(tokens):
            pair = tok + tokens[idx + 1]
            if len(pair) >= 7:
                for term in _FUZZY_DOMAIN_TERMS:
                    if abs(len(pair) - len(term)) <= 1 and DamerauLevenshtein.distance(pair, term) <= 1:
                        return True
    return False


def _history_has_product_anchor(history: list[dict[str, str]] | None) -> bool:
    if not history:
        return False
    for turn in history:
        if str(turn.get("role", "")).lower() != "user":
            continue
        content = str(turn.get("content") or "").strip()
        if content and _has_product_domain_signal(content):
            return True
    return False


def classify_chat_turn(
    query: str,
    history: list[dict[str, str]] | None = None,
) -> str:
    """Classify a chat turn into 'product', 'non_product' (casual/off-topic), or 'incomplete'."""
    text = str(query or "").strip()
    if not text:
        return "incomplete"
    cleaned = " ".join(re.sub(r"[^a-zA-Z0-9'\s]", " ", text).split())
    if not cleaned:
        return "non_product"

    has_signal = _has_product_domain_signal(text)
    if not has_signal and _EXPLICIT_CONVERSATIONAL_RE.fullmatch(cleaned):
        return "non_product"

    if has_signal:
        return "product"

    tokens = [t.replace("'", "") for t in cleaned.lower().split() if t.replace("'", "")]
    if not tokens:
        return "incomplete"

    has_anchor = _history_has_product_anchor(history)
    remaining_after_filler = [t for t in tokens if t not in _INCOMPLETE_FILLER_WORDS]

    # Valid multi-turn refinement with prior product context (e.g. "cheaper?", "show me more options")
    if has_anchor and _REFINEMENT_WITH_HISTORY_RE.search(cleaned):
        if not re.match(r"^(?:you(?:'re|\s+are)|u\s+r)\b", cleaned, re.IGNORECASE):
            if remaining_after_filler or re.search(
                r"\b(?:which\s+one|compare\s+them|more\s+options?|other\s+options?|more|another|cheaper|better|worth\s+it|alternatives?|similar)\b",
                cleaned,
                re.IGNORECASE,
            ):
                return "product"

    # Incomplete request fragments (e.g. "show me", "find me", "i want", "recommend", "what is the best")
    if not remaining_after_filler:
        if any(t in _REQUEST_STARTER_WORDS for t in tokens):
            return "incomplete"
        return "non_product"

    # Bare budget/refinement modifiers with no product and no prior context (e.g. "show me budget", "cheap")
    if not has_anchor and all(
        t in (
            _INCOMPLETE_FILLER_WORDS
            | {"budget", "cheap", "cheapest", "affordable", "cheaper", "expensive", "price", "cost",
               "more", "other", "another", "better", "smaller", "bigger"}
        )
        for t in tokens
    ):
        return "incomplete"

    # Truncated / unfinished word (standalone like "lap", "pho", "sho", or after request starter like "show me lap")
    if len(tokens) == 1:
        tok = tokens[0]
        if len(tok) <= 3 and tok not in _VALID_SHORT_PRODUCT_WORDS and tok not in _SHORT_CONVERSATIONAL_WORDS:
            return "incomplete"
        if len(tok) >= 3 and any(term.startswith(tok) and term != tok for term in _FUZZY_DOMAIN_TERMS):
            return "incomplete"
    elif (
        len(remaining_after_filler) == 1
        and any(t in _REQUEST_STARTER_WORDS for t in tokens)
        and len(remaining_after_filler[0]) >= 2
        and any(term.startswith(remaining_after_filler[0]) and term != remaining_after_filler[0] for term in _FUZZY_DOMAIN_TERMS)
    ):
        return "incomplete"

    # Everything else without product/domain signal is normal conversation or off-topic chat
    return "non_product"


def is_conversational_query(query: str, history: list[dict[str, str]] | None = None) -> bool:
    """True for non-product / casual conversation that should not retrieve catalog items."""
    return classify_chat_turn(query, history) == "non_product"


def is_incomplete_query(query: str, history: list[dict[str, str]] | None = None) -> bool:
    """True for incomplete words or unfinished requests that need user clarification."""
    return classify_chat_turn(query, history) == "incomplete"


def _conversational_fallback_reply(query: str) -> str:
    if _GREETING_RE.match(query):
        return (
            "Hello! I'm CatalogSearch Assistant. Ask me to find, compare, or recommend "
            "phones, laptops, PCs, TVs, headphones, chargers, or other electronics."
        )
    return (
        "Thank you! Feel free to ask anytime if you'd like help finding or comparing electronics."
    )


def _incomplete_fallback_reply() -> str:
    return (
        "Your message looks incomplete. Please type a more complete word or sentence telling me "
        "what product, category, brand, or budget you're looking for (for example, "
        '"budget TV under $200" or "laptop for programming").'
    )


_ANAPHORA_CLAUSE_RE = re.compile(r"\b(?:from|with|to|for)\b", re.IGNORECASE)


def _has_category(text: str) -> bool:
    return extract_query_constraints(text)["category"] is not None


def _has_anaphoric_subject(query: str) -> bool:
    """True for follow-ups like 'which one can cast from laptop?' whose subject is anaphoric."""
    lead = _ANAPHORA_CLAUSE_RE.split(query, maxsplit=1)[0]
    return bool(_ANAPHORA_RE.search(lead)) and not _has_category(lead)


def _is_follow_up(query: str, *, has_anchor: bool = True) -> bool:
    """Heuristically decide whether a query only makes sense given earlier turns."""
    probe_history = [{"role": "user", "content": "laptop"}] if has_anchor else None
    if classify_chat_turn(query, probe_history) != "product":
        return False
    if _has_anaphoric_subject(query):
        return True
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
    if len(query.split()) <= MAX_FOLLOW_UP_WORDS:
        constraints = extract_query_constraints(query)
        return bool(
            constraints["brand"]
            or constraints["budget_oriented"]
            or constraints["max_price"] is not None
            or constraints["min_price"] is not None
            or any(ch.isdigit() for ch in query)
            or _REFINEMENT_WITH_HISTORY_RE.search(query)
        )
    return False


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


def _filter_relevant_candidates(
    candidates: list[dict[str, Any]],
    *,
    min_relative_score: float = RAG_MIN_RELATIVE_SCORE,
) -> list[dict[str, Any]]:
    """Drop weak trailing hits far below the top candidate instead of padding to top_k."""
    if not candidates:
        return []
    top_score = _valid_number(candidates[0].get("score"))
    if top_score is None or top_score <= 0:
        return candidates
    floor = top_score * min_relative_score
    filtered = [
        item for item in candidates if (_valid_number(item.get("score")) or 0.0) >= floor
    ]
    return filtered or candidates[:1]


def _retrieve_for_rag(
    query: str,
    retriever: ProductRetriever,
    top_k: int,
    history: list[dict[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Retrieve grounded products using hybrid search + inferred category/budget constraints.

    Non-product conversation and incomplete fragments skip catalog retrieval; valid follow-up
    questions are condensed with `history` so they keep the prior topic.
    """
    if classify_chat_turn(query, history) != "product":
        return []

    query = condense_query(query, history)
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
            arm_hits = _retrieve_single_arm(
                query=sub_q,
                retriever=retriever,
                top_k=per_arm_k,
                inferred_cat=sub_cat,
                max_price=max_price,
            )
            arm_results.append(_filter_relevant_candidates(arm_hits))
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
    candidates = _filter_relevant_candidates(candidates)

    # When user asks for "budget" / "cheap" / "affordable", balance relevance with affordability
    if budget_oriented and len(candidates) > 1:
        priced = [c for c in candidates if _valid_number(c.get("price")) is not None]
        if priced:
            prices = [float(c["price"]) for c in priced]
            min_p, max_p = min(prices), max(prices)
            price_span = max(max_p - min_p, 1.0)
            rel_scores = [_valid_number(c.get("score")) or 0.0 for c in priced]
            min_s, max_s = min(rel_scores), max(rel_scores)
            score_span = max_s - min_s
            scored = []
            for idx, (item, raw_score) in enumerate(zip(priced, rel_scores)):
                if score_span > 1e-9:
                    rel_score = (raw_score - min_s) / score_span
                else:
                    rel_score = 1.0 - (idx / max(len(priced), 1))
                affordability = 1.0 - ((float(item["price"]) - min_p) / price_span)
                combined = 0.55 * rel_score + 0.45 * affordability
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
) -> tuple[list[dict[str, Any]], str, list[dict[str, str]] | None]:
    turn_kind = classify_chat_turn(query, history)
    if turn_kind == "incomplete":
        return (
            [],
            (
                "No catalog products were retrieved because the user's message is incomplete or too vague. "
                "Do NOT list, repeat, or recommend any products. Politely ask the user to type a more "
                "complete word or sentence specifying the product, category, brand, or budget they want "
                "(for example, 'budget TV under $200' or 'laptop for programming')."
            ),
            None,
        )
    if turn_kind == "non_product":
        return (
            [],
            (
                "No catalog products were retrieved because this is a casual or non-shopping message. "
                "Respond briefly and naturally without recommending or listing any products."
            ),
            history,
        )
    active_retriever = retriever or get_retriever()
    products = _retrieve_for_rag(query=query, retriever=active_retriever, top_k=top_k, history=history)
    return products, format_product_context(products), history


def align_products_with_answer(
    answer: str,
    candidate_products: list[dict[str, Any]],
    grounding: dict[str, Any],
) -> tuple[str, list[dict[str, Any]]]:
    """Keep only candidate products referenced in `answer` and remap `[n]` citations cleanly."""
    if not candidate_products:
        return answer, []

    cited_ids = list(dict.fromkeys(grounding.get("cited_product_ids") or []))
    if not cited_ids:
        return answer, []

    by_id = {str(p.get("product_id") or ""): (idx, p) for idx, p in enumerate(candidate_products, start=1)}
    selected: list[tuple[int, dict[str, Any]]] = [
        by_id[pid] for pid in cited_ids if pid in by_id
    ]
    if not selected:
        return answer, []

    # Keep candidate order when citations are a subset so `[n]` stays monotonic unless reordered
    old_to_new = {old_idx: new_idx for new_idx, (old_idx, _) in enumerate(selected, start=1)}
    if any(old != new for old, new in old_to_new.items()):
        def _remap_index(match: re.Match[str]) -> str:
            old_idx = int(match.group(1))
            if old_idx in old_to_new:
                return f"[{old_to_new[old_idx]}]"
            return match.group(0)

        answer = _INDEX_REF_RE.sub(_remap_index, answer)

    aligned_products = [prod for _, prod in selected]
    return answer, aligned_products


def _final_fields(
    answer: str, products: list[dict[str, Any]], query: str, client: BaseLLMClient
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    answer = normalize_markdown_answer(answer)
    grounding = analyze_grounding(answer, products, query=query)
    aligned_answer, aligned_products = align_products_with_answer(answer, products, grounding)
    grounding["cited_product_ids"] = [str(p.get("product_id") or "") for p in aligned_products]
    return aligned_products, {
        "answer": aligned_answer,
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
    products, context, llm_history = _prepare_rag(query, history, top_k, retriever)

    client = llm_client or _select_llm_client()
    try:
        answer = await client.generate(query=query, context=context, history=llm_history)
        if not answer.strip():
            raise ValueError("LLM returned an empty answer")
    except Exception as exc:
        if isinstance(client, GroundedFallbackClient):
            raise
        logger.warning(
            "LLM provider '%s' failed (%s); falling back to grounded extractive summary.", client.provider, exc
        )
        client = GroundedFallbackClient()
        answer = await client.generate(query=query, context=context, history=llm_history)

    aligned_products, fields = _final_fields(answer, products, query, client)
    return {"retrieved_products": aligned_products, **fields}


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
    The final `done` event also carries the answer-aligned `retrieved_products` list.
    Each event is {'event': str, 'data': dict}; use `format_sse()` to serialize for HTTP.
    """
    products, context, llm_history = _prepare_rag(query, history, top_k, retriever)
    yield {"event": "sources", "data": {"retrieved_products": products}}

    client = llm_client or _select_llm_client()
    parts: list[str] = []
    try:
        async for chunk in client.generate_stream(query=query, context=context, history=llm_history):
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
        async for chunk in client.generate_stream(query=query, context=context, history=llm_history):
            parts.append(chunk)
            yield {"event": "token", "data": {"token": chunk}}

    aligned_products, fields = _final_fields("".join(parts).strip(), products, query, client)
    yield {"event": "done", "data": {**fields, "retrieved_products": aligned_products}}
