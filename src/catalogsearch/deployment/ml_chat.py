"""Lightweight inference services for Chatbot ML models (Model 1 & Model 2).

- Model 1 (`ChatScopeClassifierService`): 6-class calibrated scope & mode classifier
  (`specific_product | comparison | general_shopping | off_topic | casual | incomplete`).
- Model 2 (`RelevanceRerankerService`): calibrated Learning-to-Rank product relevance
  scorer `P(relevant | query, product)` with CV-learned `tau_item` and `tau_query`.

Neither service imports pandas or training modules at runtime so startup RAM stays
minimal on 512 MB hosts.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from catalogsearch import config
from catalogsearch.preprocessing.ltr_features import extract_ltr_features

logger = logging.getLogger(__name__)

IN_DOMAIN_CHAT_SCOPES: frozenset[str] = frozenset({"specific_product", "comparison", "general_shopping"})


def _load_artifact_light(
    models_dir: Path,
    pointer_name: str,
) -> tuple[Any, dict[str, Any]]:
    pointer = models_dir / pointer_name
    if not pointer.exists():
        raise FileNotFoundError(f"Model pointer not found: {pointer}")
    metadata = json.loads(pointer.read_text(encoding="utf-8"))
    model_path = models_dir / metadata["model_file"]
    if not model_path.exists():
        raise FileNotFoundError(f"Model artifact missing: {model_path}")
    return joblib.load(model_path), metadata


class ChatScopeClassifierService:
    """Lazy-loading inference wrapper for Model 1 (6-class Chat Scope & Mode Classifier)."""

    def __init__(
        self,
        model: Any | None = None,
        metadata: dict[str, Any] | None = None,
        models_dir: Path = config.MODELS_DIR,
    ) -> None:
        self._model = model
        self._metadata: dict[str, Any] = dict(metadata or {})
        self.models_dir = models_dir
        self._load_failed = False

    def _ensure_loaded(self) -> Any | None:
        if self._model is not None:
            return self._model
        if self._load_failed:
            return None
        try:
            self._model, self._metadata = _load_artifact_light(
                self.models_dir, config.LATEST_CHAT_SCOPE_POINTER.name
            )
            return self._model
        except FileNotFoundError:
            self._load_failed = True
            return None
        except Exception as exc:
            logger.warning("Failed to load Model 1 chat scope classifier: %s", exc)
            self._load_failed = True
            return None

    @property
    def available(self) -> bool:
        return self._ensure_loaded() is not None

    @property
    def metadata(self) -> dict[str, Any]:
        self._ensure_loaded()
        return self._metadata

    @property
    def confidence_threshold(self) -> float:
        self._ensure_loaded()
        return float(self._metadata.get("confidence_threshold", config.CHAT_SCOPE_CONFIDENCE_THRESHOLD))

    @property
    def classes(self) -> list[str]:
        model = self._ensure_loaded()
        if model is None:
            return list(config.CHAT_SCOPE_LABELS)
        return [str(c) for c in model.classes_]

    def predict_batch(self, queries: list[str]) -> list[dict[str, Any]]:
        model = self._ensure_loaded()
        if model is None:
            return []
        texts = [str(q or "").strip() for q in queries]
        if not texts:
            return []

        classes = [str(c) for c in model.classes_]
        if hasattr(model, "predict_proba"):
            probs = np.asarray(model.predict_proba(texts), dtype=float)
        else:
            preds = model.predict(texts)
            probs = np.zeros((len(texts), len(classes)), dtype=float)
            for idx, lbl in enumerate(preds):
                probs[idx, classes.index(str(lbl))] = 1.0

        thr = self.confidence_threshold
        model_file = self._metadata.get("model_file")
        model_name = self._metadata.get("model_name")

        out: list[dict[str, Any]] = []
        for row in range(len(texts)):
            if not texts[row]:
                out.append(
                    {
                        "label": "incomplete",
                        "confidence": 1.0,
                        "probabilities": {c: (1.0 if c == "incomplete" else 0.0) for c in classes},
                        "low_confidence": False,
                        "in_domain": False,
                        "model_file": model_file,
                        "model_name": model_name,
                        "source": "ml_model",
                    }
                )
                continue
            best_idx = int(np.argmax(probs[row]))
            label = classes[best_idx]
            conf = float(probs[row][best_idx])
            out.append(
                {
                    "label": label,
                    "confidence": round(conf, 4),
                    "probabilities": {c: round(float(p), 4) for c, p in zip(classes, probs[row])},
                    "low_confidence": conf < thr,
                    "in_domain": label in IN_DOMAIN_CHAT_SCOPES,
                    "model_file": model_file,
                    "model_name": model_name,
                    "source": "ml_model",
                }
            )
        return out

    def predict(self, query: str) -> dict[str, Any] | None:
        batch = self.predict_batch([query])
        return batch[0] if batch else None


class RelevanceRerankerService:
    """Lazy-loading inference wrapper for Model 2 (Calibrated ML LTR Relevance Reranker)."""

    def __init__(
        self,
        model: Any | None = None,
        metadata: dict[str, Any] | None = None,
        models_dir: Path = config.MODELS_DIR,
    ) -> None:
        self._model = model
        self._metadata: dict[str, Any] = dict(metadata or {})
        self.models_dir = models_dir
        self._load_failed = False

    def _ensure_loaded(self) -> Any | None:
        if self._model is not None:
            return self._model
        if self._load_failed:
            return None
        try:
            self._model, self._metadata = _load_artifact_light(
                self.models_dir, config.LATEST_RERANKER_POINTER.name
            )
            return self._model
        except FileNotFoundError:
            self._load_failed = True
            return None
        except Exception as exc:
            logger.warning("Failed to load Model 2 relevance reranker: %s", exc)
            self._load_failed = True
            return None

    @property
    def available(self) -> bool:
        return self._ensure_loaded() is not None

    @property
    def metadata(self) -> dict[str, Any]:
        self._ensure_loaded()
        return self._metadata

    @property
    def tau_item(self) -> float:
        self._ensure_loaded()
        return float(self._metadata.get("tau_item", 0.50))

    @property
    def tau_query(self) -> float:
        self._ensure_loaded()
        return float(self._metadata.get("tau_query", 0.45))

    @staticmethod
    def _supports_retriever(retriever: Any) -> bool:
        if retriever is None:
            return False
        if not (
            hasattr(retriever, "_ensure_loaded")
            and hasattr(retriever, "_bm25_scores")
            and hasattr(retriever, "_tfidf_scores")
            and hasattr(retriever, "_title_coverage")
            and hasattr(retriever, "_correct_query")
        ):
            return False
        try:
            bundle = retriever._ensure_loaded()
            return (
                isinstance(bundle, dict)
                and "products" in bundle
                and len(bundle["products"]) >= 25
                and "bm25" in bundle
                and "tfidf_vectorizer" in bundle
                and "tfidf_matrix" in bundle
            )
        except Exception:
            return False

    def score_candidates(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        retriever: Any,
    ) -> list[float] | None:
        """Return calibrated P(relevant | query, product) for each candidate, or None if unavailable."""
        model = self._ensure_loaded()
        if model is None or not candidates or not self._supports_retriever(retriever):
            return None
        try:
            feats = extract_ltr_features(query, candidates, retriever)
            probs = np.asarray(model.predict_proba(feats)[:, 1], dtype=float)
            return [float(p) for p in probs]
        except Exception as exc:
            logger.warning("Model 2 relevance reranker scoring failed; falling back: %s", exc)
            return None

    def rerank_and_filter(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        retriever: Any,
        *,
        is_comparison: bool = False,
        is_pure_price_filter: bool = False,
        has_history: bool = False,
        tau_item: float | None = None,
        tau_query: float | None = None,
        keep_top_if_passed: bool = True,
    ) -> dict[str, Any] | None:
        """Score, attach `ml_relevance_score`, sort, and threshold candidates via Model 2."""
        if not candidates:
            return {
                "products": [],
                "passed_gate": False,
                "max_relevance": 0.0,
                "tau_item": self.tau_item if tau_item is None else float(tau_item),
                "tau_query": self.tau_query if tau_query is None else float(tau_query),
                "model_file": self._metadata.get("model_file"),
            }

        probs = self.score_candidates(query, candidates, retriever)
        if probs is None:
            return None

        eff_tau_item = self.tau_item if tau_item is None else float(tau_item)
        eff_tau_query = self.tau_query if tau_query is None else float(tau_query)

        enriched: list[tuple[float, float, int, dict[str, Any]]] = []
        for idx, (cand, prob) in enumerate(zip(candidates, probs)):
            copy_item = dict(cand)
            copy_item["ml_relevance_score"] = round(float(prob), 4)
            stage1 = float(copy_item.get("score") or 0.0)
            enriched.append((float(prob), stage1, idx, copy_item))

        if is_pure_price_filter:
            # Pure price-bound queries ("under $800") have no lexical terms to score; keep Stage-1 order.
            return {
                "products": [item for _, _, _, item in enriched],
                "passed_gate": True,
                "max_relevance": round(max(probs), 4),
                "tau_item": eff_tau_item,
                "tau_query": eff_tau_query,
                "model_file": self._metadata.get("model_file"),
            }

        # Sort descending by calibrated ML relevance probability (Stage-1 score as tie-breaker)
        enriched.sort(key=lambda tup: (-tup[0], -tup[1], tup[2]))
        sorted_items = [item for _, _, _, item in enriched]
        max_rel = enriched[0][0]

        gate_floor = eff_tau_query * 0.70 if has_history else eff_tau_query
        if max_rel < gate_floor:
            return {
                "products": [],
                "top_scored": sorted_items[:1],
                "passed_gate": False,
                "max_relevance": round(max_rel, 4),
                "tau_item": eff_tau_item,
                "tau_query": eff_tau_query,
                "model_file": self._metadata.get("model_file"),
            }

        if is_comparison:
            item_floor = eff_tau_item
        else:
            # Combine calibrated absolute floor with a mild relative cliff so padding items are dropped
            item_floor = max(eff_tau_item, max_rel * 0.65)
            if max_rel < eff_tau_item:
                item_floor = max_rel * 0.70

        kept = [item for prob, _, _, item in enriched if prob >= item_floor]
        if not kept and keep_top_if_passed:
            kept = sorted_items[:1]

        return {
            "products": kept,
            "passed_gate": True,
            "max_relevance": round(max_rel, 4),
            "tau_item": eff_tau_item,
            "tau_query": eff_tau_query,
            "model_file": self._metadata.get("model_file"),
        }


_DEFAULT_CHAT_SCOPE_SERVICE: ChatScopeClassifierService | None = None
_DEFAULT_RERANKER_SERVICE: RelevanceRerankerService | None = None


def get_chat_scope_service() -> ChatScopeClassifierService:
    global _DEFAULT_CHAT_SCOPE_SERVICE
    if _DEFAULT_CHAT_SCOPE_SERVICE is None:
        _DEFAULT_CHAT_SCOPE_SERVICE = ChatScopeClassifierService()
    return _DEFAULT_CHAT_SCOPE_SERVICE


def get_reranker_service() -> RelevanceRerankerService:
    global _DEFAULT_RERANKER_SERVICE
    if _DEFAULT_RERANKER_SERVICE is None:
        _DEFAULT_RERANKER_SERVICE = RelevanceRerankerService()
    return _DEFAULT_RERANKER_SERVICE


def reset_ml_chat_services() -> None:
    global _DEFAULT_CHAT_SCOPE_SERVICE, _DEFAULT_RERANKER_SERVICE
    _DEFAULT_CHAT_SCOPE_SERVICE = None
    _DEFAULT_RERANKER_SERVICE = None
