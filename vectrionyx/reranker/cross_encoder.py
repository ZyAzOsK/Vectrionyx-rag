"""
Cross-encoder reranker using a PyTorch-backed SentenceTransformer CrossEncoder.

The cross-encoder attends jointly to the query and each candidate document,
producing a relevance score that is significantly more accurate than the
bi-encoder similarity used in the retrieval stage.

Two-stage pipeline rationale:
    Stage 1 (retrieval): Fast bi-encoder retrieves top-50 candidates (high recall)
    Stage 2 (reranking): Slower cross-encoder scores all 50 and selects top-10 (high precision)
"""

from __future__ import annotations

import math
from typing import Optional

from config import settings


def _sigmoid(x: float) -> float:
    """Map unbounded logit to (0, 1) probability. Clamps extreme values to avoid overflow."""
    x = max(-500.0, min(500.0, x))
    return 1.0 / (1.0 + math.exp(-x))


class CrossEncoderReranker:
    """Reranks candidate documents using a cross-encoder model (PyTorch).

    The cross-encoder processes each (query, document) pair through a
    transformer, returning a scalar relevance score. Pairs are then sorted
    by score and the top-k are returned.
    """


    def __init__(
        self,
        model_name: str = settings.reranker_model,
        device: str = settings.device,
        top_k: int = settings.rerank_top_k,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.top_k = top_k
        self._model = None

    def _load(self) -> None:
        """Lazy-load the CrossEncoder model."""
        from sentence_transformers import CrossEncoder  # type: ignore

        self._model = CrossEncoder(
            self.model_name,
            device=self.device,
        )

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def rerank(
        self,
        query: str,
        candidates: list[dict],
        top_k: Optional[int] = None,
    ) -> list[dict]:
        """Score and rerank candidate documents.

        Args:
            query: The user query string.
            candidates: List of result dicts from the hybrid retriever.
                        Each must have at least a "text" field.
            top_k: Number of top results to return. Defaults to self.top_k.

        Returns:
            Sorted list of result dicts (highest relevance first), each
            augmented with a "rerank_score" field.
        """
        if self._model is None:
            self._load()

        if not candidates:
            return []

        k = top_k or self.top_k

        texts = [c["text"] for c in candidates]
        pairs = [(query, t) for t in texts]

        scores = self._model.predict(pairs, show_progress_bar=False)

        # ms-marco cross-encoders output unbounded logits.
        # Apply sigmoid to map into (0, 1) so the corrective gate thresholds are meaningful.
        reranked = [
            {**candidate, "rerank_score": _sigmoid(float(score))}
            for candidate, score in zip(candidates, scores)
        ]
        reranked.sort(key=lambda x: x["rerank_score"], reverse=True)
        return reranked[:k]

    @property
    def is_loaded(self) -> bool:
        return self._model is not None


_reranker: CrossEncoderReranker | None = None


def get_reranker() -> CrossEncoderReranker:
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoderReranker()
    return _reranker
