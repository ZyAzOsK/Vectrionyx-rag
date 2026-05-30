"""
Sparse BM25 retriever for exact keyword matching.

Maintains a tokenized in-memory corpus and uses rank_bm25's BM25Okapi
to rank documents by keyword relevance.

BM25 complements dense retrieval by excelling at:
    - Exact term matches (invoice numbers, codes, proper nouns)
    - Technical jargon and rare terms that embedding models may underrepresent
"""

from __future__ import annotations

import re
from typing import Optional

from config import settings
from vectrionyx.embeddings.chunker import TextChunk


def _tokenize(text: str) -> list[str]:
    """Lowercase and split text into tokens, stripping punctuation."""
    text = text.lower()
    tokens = re.findall(r"\b[a-z0-9]+\b", text)
    return tokens


class SparseRetriever:
    """In-memory BM25 retriever that mirrors the ChromaDB index."""

    def __init__(self) -> None:
        # Parallel lists: each index corresponds to one chunk
        self._chunk_ids: list[str] = []
        self._texts: list[str] = []
        self._metadatas: list[dict] = []
        self._tokenized: list[list[str]] = []
        self._bm25 = None  # rank_bm25.BM25Okapi instance, rebuilt on add

    # ------------------------------------------------------------------ #
    # Indexing
    # ------------------------------------------------------------------ #

    def add_chunks(self, chunks: list[TextChunk]) -> int:
        """Add chunks to the BM25 index.

        Rebuilds the BM25 index after insertion (O(n) but fine for our scale).

        Args:
            chunks: TextChunk objects to index.

        Returns:
            Number of chunks added.
        """
        new_ids = {c.chunk_id for c in chunks}

        # Avoid re-adding chunks that are already indexed
        for chunk in chunks:
            if chunk.chunk_id in self._chunk_ids:
                continue
            self._chunk_ids.append(chunk.chunk_id)
            self._texts.append(chunk.text)
            self._metadatas.append(chunk.to_chroma_metadata())
            self._tokenized.append(_tokenize(chunk.text))

        self._rebuild_index()
        return len(new_ids)

    def remove_source(self, source: str) -> int:
        """Remove all chunks belonging to a given source document."""
        indices_to_keep = [
            i for i, meta in enumerate(self._metadatas)
            if meta.get("source") != source
        ]
        removed = len(self._chunk_ids) - len(indices_to_keep)

        self._chunk_ids = [self._chunk_ids[i] for i in indices_to_keep]
        self._texts = [self._texts[i] for i in indices_to_keep]
        self._metadatas = [self._metadatas[i] for i in indices_to_keep]
        self._tokenized = [self._tokenized[i] for i in indices_to_keep]

        if self._tokenized:
            self._rebuild_index()
        else:
            self._bm25 = None

        return removed

    def _rebuild_index(self) -> None:
        """Rebuild the BM25Okapi index from the current tokenized corpus."""
        if not self._tokenized:
            return
        from rank_bm25 import BM25Okapi  # type: ignore
        self._bm25 = BM25Okapi(self._tokenized)

    # ------------------------------------------------------------------ #
    # Retrieval
    # ------------------------------------------------------------------ #

    def search(
        self,
        query: str,
        top_k: int = settings.retrieval_top_k,
        filter_category: Optional[str] = None,
    ) -> list[dict]:
        """Rank documents by BM25 relevance score.

        Args:
            query: The user query string.
            top_k: Maximum number of results to return.
            filter_category: If set, only return chunks from this category.

        Returns:
            List of result dicts with keys: chunk_id, text, score, metadata, retriever.
        """
        if self._bm25 is None or not self._tokenized:
            return []

        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        raw_scores = self._bm25.get_scores(query_tokens)

        # Build candidate list, applying category filter
        candidates: list[dict] = []
        for i, score in enumerate(raw_scores):
            meta = self._metadatas[i]
            if filter_category and meta.get("document_category") != filter_category:
                continue
            if score > 0:
                candidates.append({
                    "chunk_id": self._chunk_ids[i],
                    "text": self._texts[i],
                    "score": float(score),
                    "metadata": meta,
                    "retriever": "sparse",
                })

        candidates.sort(key=lambda x: x["score"], reverse=True)
        return candidates[:top_k]

    # ------------------------------------------------------------------ #
    # Utility
    # ------------------------------------------------------------------ #

    def count(self) -> int:
        return len(self._chunk_ids)

    def reset(self) -> None:
        self._chunk_ids = []
        self._texts = []
        self._metadatas = []
        self._tokenized = []
        self._bm25 = None


_sparse_retriever: SparseRetriever | None = None


def get_sparse_retriever() -> SparseRetriever:
    global _sparse_retriever
    if _sparse_retriever is None:
        _sparse_retriever = SparseRetriever()
    return _sparse_retriever
