"""Shared text preprocessing pipeline used by both the ML classifier and IR retrieval."""

from __future__ import annotations

import re
import unicodedata

from catalogsearch import config

# Preserve hyphenated product identifiers like wh-1000xm5, usb-c, 3-in-1, rtx-4060
TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*", re.IGNORECASE)
WHITESPACE_RE = re.compile(r"\s+")
CURRENCY_RE = re.compile(r"\$\s*(\d+(?:,\d{3})*(?:\.\d+)?)")


def normalize_text(raw: str) -> str:
    """Unicode-normalize, lowercase, standardize units/currency, and collapse whitespace."""
    if not isinstance(raw, str):
        raw = "" if raw is None else str(raw)
    text = unicodedata.normalize("NFKC", raw).lower()
    text = re.sub(r"[\u2010-\u2014\u2212]", "-", text).replace("|", " ")
    # Convert "$1,000" -> "1000 usd" so price constraints remain searchable tokens
    text = CURRENCY_RE.sub(lambda m: f" {m.group(1).replace(',', '')} usd ", text)
    text = WHITESPACE_RE.sub(" ", text).strip()
    return text


def tokenize(text: str) -> list[str]:
    """Extract lowercase alphanumeric and hyphenated tokens (preserving model codes)."""
    if not text:
        return []
    return TOKEN_RE.findall(text.lower())


def remove_stopwords(tokens: list[str], keep_intent_words: bool = True) -> list[str]:
    """Filter low-signal stopwords while optionally retaining informational intent cues."""
    if keep_intent_words:
        stop_set = config.BASE_STOPWORDS - config.INTENT_SIGNAL_WORDS
    else:
        stop_set = config.BASE_STOPWORDS | config.INTENT_SIGNAL_WORDS
    return [tok for tok in tokens if tok not in stop_set]


def preprocess_tokens(raw: str, keep_intent_words: bool = True) -> list[str]:
    """Normalize, tokenize, and stopword-filter raw text into a list of tokens."""
    normalized = normalize_text(raw)
    tokens = tokenize(normalized)
    return remove_stopwords(tokens, keep_intent_words=keep_intent_words)


def preprocess_text(raw: str, keep_intent_words: bool = True) -> str:
    """Shared contract: normalize + tokenize + remove stopwords -> clean string."""
    return " ".join(preprocess_tokens(raw, keep_intent_words=keep_intent_words))


def search_tokens(raw: str) -> list[str]:
    """Keep complete model codes and add their compact spellings for lexical search."""
    tokens = preprocess_tokens(raw, keep_intent_words=False)
    variants = [token.replace("-", "") for token in tokens if "-" in token]
    # Adjacent generations often share the family prefix (e.g. WH-1000XM4/5/6).
    for token in tokens:
        model = re.fullmatch(r"([a-z]+-\d+[a-z]+)\d+[a-z]?", token)
        if model:
            variants.append(model[1])
    return tokens + variants


def lexical_query_tokens(raw: str) -> list[str]:
    """Translate shopper shorthand to catalog spellings before lexical ranking."""
    text = normalize_text(raw)
    # Product feeds vary in spacing, spelling and abbreviation of the same spec.
    text = re.sub(r"\b(?:usb[\s-]*(?:type[\s-]*)?c|type[\s-]c)\b", "usb-c", text)
    text = re.sub(r"\b(?:active\s+)?noise[\s-]+cancel(?:l?ing|lation)\b", "anc", text)
    text = re.sub(r"\b(\d+)\s*(?:watts?\b|w\b)", r"\1w", text)
    text = re.sub(r"\b(\d+)\s+(mah|gb|tb|hz)\b", r"\1\2", text)
    return search_tokens(text)
