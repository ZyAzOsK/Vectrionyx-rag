"""
Dense embedding encoder using SentenceTransformer (PyTorch-backed).

Wraps the sentence-transformers library to produce normalized float32 embeddings
suitable for cosine similarity search in ChromaDB.
"""

from __future__ import annotations

from typing import Optional, Union

import numpy as np

from config import settings


class TextEncoder:
    """Encodes texts into dense vector embeddings via SentenceTransformer.

    Lazy-loads the underlying PyTorch model on first use to avoid startup
    overhead in processes that may not need embeddings.
    """

    def __init__(
        self,
        model_name: str = settings.embedding_model,
        device: str = settings.device,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self._model = None

    def _load(self) -> None:
        """Lazy-load the SentenceTransformer model."""
        from sentence_transformers import SentenceTransformer  # type: ignore

        self._model = SentenceTransformer(self.model_name, device=self.device)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def encode(
        self,
        texts: Union[str, list[str]],
        batch_size: int = 32,
        show_progress: bool = False,
        normalize: bool = True,
    ) -> np.ndarray:
        """Encode one or more texts into dense embeddings.

        Args:
            texts: A single string or list of strings.
            batch_size: Number of texts per encoding batch.
            show_progress: Show a tqdm progress bar for large corpora.
            normalize: L2-normalize embeddings (required for cosine similarity).

        Returns:
            Float32 numpy array of shape (n_texts, embedding_dim).
        """
        if self._model is None:
            self._load()

        if isinstance(texts, str):
            texts = [texts]

        embeddings: np.ndarray = self._model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=normalize,
            device=self.device,
            convert_to_numpy=True,
        )
        return embeddings.astype(np.float32)

    def encode_one(self, text: str, normalize: bool = True) -> np.ndarray:
        """Convenience method to encode a single text.

        Returns:
            1D float32 array of shape (embedding_dim,).
        """
        return self.encode([text], normalize=normalize)[0]

    @property
    def embedding_dim(self) -> int:
        """Return the output embedding dimension of the loaded model."""
        if self._model is None:
            self._load()
        return int(self._model.get_sentence_embedding_dimension())

    @property
    def is_loaded(self) -> bool:
        return self._model is not None


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

_encoder: Optional[TextEncoder] = None


def get_encoder() -> TextEncoder:
    """Return (and lazily instantiate) the module-level encoder singleton."""
    global _encoder
    if _encoder is None:
        _encoder = TextEncoder()
    return _encoder
