"""Feature extraction pipeline for the 6-class ML Chat Scope & Mode Classifier."""

from __future__ import annotations

import re
from typing import Iterable

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from catalogsearch import config
from catalogsearch.preprocessing.features import CLASSIFIER_TOKEN_PATTERN
from catalogsearch.preprocessing.text_pipeline import correct_query_typos, normalize_text, tokenize

_COMPARE_CUE_RE = re.compile(
    r"\b(?:vs\.?|versus|compare|comparison|difference(?:s)?\s+between|which\s+is\s+better|choose\s+between)\b",
    re.IGNORECASE,
)
_PRICE_CUE_RE = re.compile(
    r"(?:\$\s*\d+|\b(?:under|below|less\s+than|over|above|between)\s+\$?\d+|\b(?:budget|cheap|cheapest|affordable)\b)",
    re.IGNORECASE,
)
_MULTI_OPTION_RE = re.compile(
    r"\b(?:best|top|recommend|recommendations?|suggest|list|options?|alternatives?|budget|cheap|cheapest|affordable|"
    r"under\s+\$?\d+|below\s+\$?\d+|which\s+(?:one|ones|laptop|phone|tv|headphones|earbuds|tablet|monitor|charger|power\s*bank|speaker|smartwatch|printer)|"
    r"phones|laptops|pcs|desktops|tvs|tablets|monitors|earbuds|speakers|smartwatches|chargers|powerbanks|printers|keyboards)\b",
    re.IGNORECASE,
)
_SPECIFIC_MODEL_RE = re.compile(
    r"\b(?:"
    r"macbook\s+(?:pro|air)?\s*(?:\d{2}(?:\s*-?\s*in(?:ch(?:es)?)?|\"|'')?)?\s*(?:m[1-5](?:\s+(?:pro|max|ultra))?|core\s+i[3579]|20\d{2})|"
    r"macbook\s+(?:pro|air)\s+\d{2}(?:\s*-?\s*in(?:ch(?:es)?)?|\"|'')?|"
    r"mac\s+(?:air|pro|m[1-5])|m[1-5](?:\s+(?:pro|max))?\s+(?:mac|air|pro)|"
    r"iphone\s+\d{1,2}(?:\s+(?:pro(?:\s+max)?|plus|mini|se|air))?|"
    r"ipad\s+(?:pro|air|mini)?\s*(?:m[1-5]|\d{1,2}(?:th|st|nd|rd)?\s*gen|\d{1,2}\.?\d?\s*-?\s*in)|"
    r"airpods\s+(?:pro|max|\d)|"
    r"galaxy\s+(?:s\d{2}|z\s*(?:fold|flip)\s*\d|a\d{2}|tab\s+[a-z]\d+|buds\s*\d*(?:\s*pro)?|watch\s*\d)(?:\s+(?:ultra|plus|pro|fe|5g))?|"
    r"pixel\s+\d{1,2}(?:a|\s+pro(?:\s+xl)?|\s+fold)?|"
    r"redmi\s+note\s+\d{1,2}(?:\s+(?:pro|plus|ultra))?|"
    r"oneplus\s+(?:\d{1,2}[rt]?|nord(?:\s+\w+)?)|"
    r"(?:thinkpad|ideapad|zenbook|vivobook|latitude|inspiron|xps|spectre|pavilion|rog|legion|omen|surface)\s+[a-z0-9-]{2,}|"
    r"(?:wh|wf)-?\d{3,4}xm\d|qc\d{2}|quietcomfort(?:\s+(?:ultra|\d{2}))?|(?:vw|vu)\d{2}[a-z0-9]*"
    r")\b",
    re.IGNORECASE,
)


class TypoNormalizedTextTransformer(BaseEstimator, TransformerMixin):
    """Apply safe electronics typo correction + lowercase normalization before TF-IDF."""

    def fit(self, X: Iterable[str], y: Iterable[str] | None = None) -> "TypoNormalizedTextTransformer":
        return self

    def transform(self, X: Iterable[str]) -> list[str]:
        out: list[str] = []
        for raw in X:
            text = str(raw or "").strip()
            fixed, _ = correct_query_typos(text)
            out.append(normalize_text(fixed))
        return out


class ChatScopeMetaFeatureExtractor(BaseEstimator, TransformerMixin):
    """Handcrafted linguistic, domain, and structural features for chatbot scope & mode classification."""

    FEATURE_NAMES: tuple[str, ...] = (
        "char_len",
        "word_count",
        "has_question_mark",
        "starts_with_question_word",
        "has_compare_cue",
        "has_or_product_compare",
        "has_multi_option_cue",
        "has_specific_model_id",
        "model_token_count",
        "has_price_cue",
        "has_electronics_signal",
        "electronics_token_ratio",
        "has_non_electronic_cue",
        "non_electronic_only",
        "is_casual_match",
        "filler_only_request",
        "has_truncated_prefix",
        "has_refinement_cue",
    )

    def fit(self, X: Iterable[str], y: Iterable[str] | None = None) -> "ChatScopeMetaFeatureExtractor":
        return self

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        return np.array(self.FEATURE_NAMES)

    def transform(self, X: Iterable[str]) -> np.ndarray:
        # Local imports keep the transformer lightweight and avoid circular module import at load time.
        from catalogsearch.deployment.guardrails import (
            _CASUAL_CONVERSATION_RE,
            _FUZZY_DOMAIN_TERMS,
            _INCOMPLETE_FILLER_WORDS,
            _NON_ELECTRONIC_CONTEXT_RE,
            _NON_ELECTRONIC_PRODUCT_RE,
            _OFF_TOPIC_INFO_RE,
            _REFINEMENT_WITH_HISTORY_RE,
            _REQUEST_STARTER_WORDS,
            _SHORT_CONVERSATIONAL_WORDS,
            _STRICT_ELECTRONICS_RE,
            _VALID_SHORT_PRODUCT_WORDS,
            _has_strict_electronics_signal,
            _is_electronics_model_token,
            _only_price_and_refinement_tokens,
            _has_price_constraint,
        )
        from catalogsearch.deployment.rag import split_comparison_query

        rows: list[list[float]] = []
        for raw in X:
            text = str(raw or "").strip()
            cleaned = " ".join(re.sub(r"[^a-zA-Z0-9'\s]", " ", text).split())
            fixed, _ = correct_query_typos(text)
            low = fixed.lower()
            raw_tokens = [t.replace("'", "") for t in cleaned.lower().split() if t.replace("'", "")]
            norm_tokens = tokenize(normalize_text(fixed))
            n_words = max(len(raw_tokens), 1)
            first_word = raw_tokens[0] if raw_tokens else ""

            has_elec = _has_strict_electronics_signal(text) or _has_strict_electronics_signal(fixed)
            elec_matches = len(_STRICT_ELECTRONICS_RE.findall(fixed))
            has_non_elec = bool(
                _NON_ELECTRONIC_CONTEXT_RE.search(text)
                or _OFF_TOPIC_INFO_RE.search(text)
                or _NON_ELECTRONIC_PRODUCT_RE.search(text)
            )
            non_elec_only = has_non_elec and not has_elec
            is_casual = bool(cleaned and not has_elec and _CASUAL_CONVERSATION_RE.fullmatch(cleaned))

            rem_after_filler = [t for t in raw_tokens if t not in _INCOMPLETE_FILLER_WORDS]
            filler_only_req = bool(
                raw_tokens
                and not has_elec
                and not is_casual
                and (
                    (not rem_after_filler and any(t in _REQUEST_STARTER_WORDS for t in raw_tokens))
                    or all(
                        t
                        in (
                            _INCOMPLETE_FILLER_WORDS
                            | {
                                "budget", "cheap", "cheapest", "affordable", "cheaper", "expensive",
                                "price", "cost", "more", "other", "another", "better", "smaller", "bigger",
                            }
                        )
                        for t in raw_tokens
                    )
                )
            )

            truncated = False
            if len(raw_tokens) == 1:
                tok = raw_tokens[0]
                if len(tok) <= 3 and tok not in _VALID_SHORT_PRODUCT_WORDS and tok not in _SHORT_CONVERSATIONAL_WORDS:
                    truncated = True
                elif len(tok) >= 3 and any(term.startswith(tok) and term != tok for term in _FUZZY_DOMAIN_TERMS):
                    truncated = True
            elif (
                len(rem_after_filler) == 1
                and any(t in _REQUEST_STARTER_WORDS for t in raw_tokens)
                and len(rem_after_filler[0]) >= 2
                and any(
                    term.startswith(rem_after_filler[0]) and term != rem_after_filler[0]
                    for term in _FUZZY_DOMAIN_TERMS
                )
            ):
                truncated = True

            model_tok_count = sum(1 for tok in norm_tokens if _is_electronics_model_token(tok))
            has_specific_model = bool(_SPECIFIC_MODEL_RE.search(low) or model_tok_count > 0)
            split_arms = split_comparison_query(fixed)
            has_or_cmp = bool(len(split_arms) >= 2 and re.search(r"\bor\b", low))
            has_pure_price_ref = bool(
                (_has_price_constraint(text) and _only_price_and_refinement_tokens(cleaned))
                or bool(_REFINEMENT_WITH_HISTORY_RE.search(cleaned))
            )

            rows.append(
                [
                    float(len(text)),
                    float(len(raw_tokens)),
                    1.0 if "?" in text else 0.0,
                    1.0 if first_word in config.QUESTION_STARTER_WORDS else 0.0,
                    1.0 if _COMPARE_CUE_RE.search(low) else 0.0,
                    1.0 if has_or_cmp else 0.0,
                    1.0 if _MULTI_OPTION_RE.search(low) else 0.0,
                    1.0 if has_specific_model else 0.0,
                    float(model_tok_count),
                    1.0 if _PRICE_CUE_RE.search(low) else 0.0,
                    1.0 if has_elec else 0.0,
                    min(1.0, float(elec_matches) / float(n_words)),
                    1.0 if has_non_elec else 0.0,
                    1.0 if non_elec_only else 0.0,
                    1.0 if is_casual else 0.0,
                    1.0 if filler_only_req else 0.0,
                    1.0 if truncated else 0.0,
                    1.0 if has_pure_price_ref else 0.0,
                ]
            )
        return np.asarray(rows, dtype=np.float64).reshape(-1, len(self.FEATURE_NAMES))


def build_chat_scope_feature_pipeline() -> FeatureUnion:
    """Word TF-IDF + char_wb TF-IDF (typo-resilient) + scaled chat meta-features."""
    word_branch = Pipeline(
        [
            ("norm", TypoNormalizedTextTransformer()),
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=4000,
                    sublinear_tf=True,
                    token_pattern=CLASSIFIER_TOKEN_PATTERN,
                ),
            ),
        ]
    )
    char_branch = Pipeline(
        [
            ("norm", TypoNormalizedTextTransformer()),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    max_features=4000,
                    sublinear_tf=True,
                ),
            ),
        ]
    )
    meta_branch = Pipeline(
        [
            ("extract", ChatScopeMetaFeatureExtractor()),
            ("scale", StandardScaler()),
        ]
    )
    return FeatureUnion(
        [
            ("word_tfidf", word_branch),
            ("char_tfidf", char_branch),
            ("meta", meta_branch),
        ]
    )
