"""Intent classifier inference service."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.pipeline import Pipeline

from catalogsearch import config
from catalogsearch.data_collection.label_queries import load_intent_dataset
from catalogsearch.training.train_classifier import (
    build_classifier_pipeline,
    load_latest_model,
    save_model_artifact,
)


class IntentClassifierService:
    """Lazy-loading wrapper around the latest versioned intent classifier."""

    def __init__(
        self,
        model: Pipeline | None = None,
        models_dir: Path = config.MODELS_DIR,
    ) -> None:
        self._model = model
        self._metadata: dict[str, Any] = {}
        self.models_dir = models_dir

    def _ensure_loaded(self) -> Pipeline:
        if self._model is not None:
            return self._model
        try:
            self._model, self._metadata = load_latest_model(self.models_dir)
        except FileNotFoundError:
            # Bootstrap baseline model from labelled queries if none has been saved yet
            df = load_intent_dataset()
            pipe = build_classifier_pipeline("logistic_regression")
            pipe.fit(df["query"].astype(str), df["label"].astype(str))
            save_model_artifact(pipe, model_name="logistic_regression", models_dir=self.models_dir)
            self._model, self._metadata = load_latest_model(self.models_dir)
        return self._model

    @property
    def metadata(self) -> dict[str, Any]:
        self._ensure_loaded()
        return self._metadata

    def predict(self, query: str) -> dict[str, Any]:
        """Classify a single query and return {'label': 'search'|'info', 'confidence': float}."""
        clean_query = str(query or "").strip()
        if not clean_query:
            return {"label": "search", "confidence": 0.5}

        model = self._ensure_loaded()
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba([clean_query])[0]
            best_idx = int(np.argmax(probs))
            label = str(model.classes_[best_idx])
            confidence = float(probs[best_idx])
        else:
            label = str(model.predict([clean_query])[0])
            confidence = 1.0

        return {
            "label": label,
            "confidence": round(confidence, 4),
        }


_DEFAULT_SERVICE: IntentClassifierService | None = None


def get_classifier_service() -> IntentClassifierService:
    """Return process-wide singleton IntentClassifierService."""
    global _DEFAULT_SERVICE
    if _DEFAULT_SERVICE is None:
        _DEFAULT_SERVICE = IntentClassifierService()
    return _DEFAULT_SERVICE


def reset_classifier_service() -> None:
    """Reset cached singleton (useful after retraining or in unit tests)."""
    global _DEFAULT_SERVICE
    _DEFAULT_SERVICE = None


def classify_intent(query: str) -> dict[str, Any]:
    """Module contract: returns {'label': 'search'|'info', 'confidence': float}."""
    return get_classifier_service().predict(query)
