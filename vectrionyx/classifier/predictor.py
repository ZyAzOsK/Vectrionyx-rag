"""
Confidence-aware document classifier for inference.

Loads the trained scikit-learn model and exposes a predictor with three
confidence tiers:
    - HIGH  (>= classifier_confidence_high): confident prediction
    - MED   (classifier_confidence_low < p < classifier_confidence_high): uncertain
    - LOW   (<= classifier_confidence_low): unknown / flag for human review
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional

import joblib
import numpy as np

from config import settings


class ConfidenceTier(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


@dataclass
class ClassificationResult:
    """Result from a single document classification."""

    predicted_class: str
    confidence: float
    confidence_tier: ConfidenceTier
    top_predictions: list[dict]  # [{"class": str, "probability": float}]
    requires_human_review: bool
    model_metadata: Optional[dict] = None


class DocumentClassifier:
    """Loads the saved scikit-learn classifier and performs confidence-aware inference."""

    def __init__(self) -> None:
        self._model = None
        self._metadata: dict = {}
        self._classes: list[str] = []

    def load(self) -> "DocumentClassifier":
        """Load the model from disk. Call this before predict()."""
        model_path = Path(settings.classifier_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"No trained classifier found at {model_path}. "
                "Run `python -m vectrionyx.classifier.train` first."
            )
        payload = joblib.load(model_path)
        self._model = payload["model"]
        self._metadata = payload.get("metadata", {})
        self._classes = list(self._model.classes_)
        return self

    def predict(self, text: str) -> ClassificationResult:
        """Classify a document with confidence scoring.

        Args:
            text: The raw document text to classify.

        Returns:
            ClassificationResult with predicted class, probabilities, and tier.
        """
        if self._model is None:
            self.load()

        proba = self._model.predict_proba([text])[0]
        top_idx = int(np.argmax(proba))
        confidence = float(proba[top_idx])
        predicted_class = self._classes[top_idx]

        # Sort all predictions by probability descending, take top 3
        sorted_preds = sorted(
            zip(self._classes, proba.tolist()),
            key=lambda x: x[1],
            reverse=True,
        )
        top_predictions = [
            {"class": cls, "probability": round(prob, 4)}
            for cls, prob in sorted_preds[:3]
        ]

        # Assign confidence tier and human-review flag
        if confidence >= settings.classifier_confidence_high:
            tier = ConfidenceTier.HIGH
            requires_review = False
        elif confidence >= settings.classifier_confidence_low:
            tier = ConfidenceTier.MEDIUM
            requires_review = False
        else:
            tier = ConfidenceTier.LOW
            predicted_class = "Unknown"
            requires_review = True

        return ClassificationResult(
            predicted_class=predicted_class,
            confidence=round(confidence, 4),
            confidence_tier=tier,
            top_predictions=top_predictions,
            requires_human_review=requires_review,
            model_metadata=self._metadata,
        )

    def predict_batch(self, texts: list[str]) -> list[ClassificationResult]:
        """Classify multiple documents at once."""
        return [self.predict(t) for t in texts]

    @property
    def classes(self) -> list[str]:
        if self._model is None:
            self.load()
        return self._classes

    @property
    def is_loaded(self) -> bool:
        return self._model is not None


# Module-level singleton — lazy-loaded on first use
_classifier: Optional[DocumentClassifier] = None


def get_classifier() -> DocumentClassifier:
    """Return (and lazily load) the module-level classifier singleton."""
    global _classifier
    if _classifier is None or not _classifier.is_loaded:
        _classifier = DocumentClassifier().load()
    return _classifier
