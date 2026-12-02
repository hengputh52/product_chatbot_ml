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
    text = text.replace("\u2013", "-").replace("\u2014", "-").replace("|", " ")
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
