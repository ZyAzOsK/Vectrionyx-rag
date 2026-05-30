"""
Dense vector retriever backed by ChromaDB.

Stores document chunk embeddings and supports semantic similarity search
with optional metadata filtering by document category.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from config import settings
from vectrionyx.embeddings.chunker import TextChunk
from vectrionyx.embeddings.encoder import get_encoder


class DenseRetriever:
    """Manages the ChromaDB collection for dense vector search."""

    def __init__(
        self,
        collection_name: str = settings.chroma_collection,
        persist_directory: str = settings.chroma_db_path,
    ) -> None:
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self._client = None
        self._collection = None

    def _ensure_connected(self) -> None:
        """Lazily initialize the ChromaDB client and collection."""
        if self._collection is not None:
            return

        import chromadb  # type: ignore

        self._client = chromadb.PersistentClient(path=self.persist_directory)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    # ------------------------------------------------------------------ #
    # Indexing
    # ------------------------------------------------------------------ #

    def add_chunks(self, chunks: list[TextChunk]) -> int:
        """Encode and index a list of chunks into ChromaDB.

        Args:
            chunks: TextChunk objects from the chunker.

        Returns:
            Number of chunks successfully added.
        """
        self._ensure_connected()
        encoder = get_encoder()

        texts = [c.text for c in chunks]
        embeddings = encoder.encode(texts, show_progress=len(texts) > 50)

        ids = [c.chunk_id for c in chunks]
        metadatas = [c.to_chroma_metadata() for c in chunks]

        # ChromaDB upsert: silently updates existing chunks with same ID
        self._collection.upsert(
            ids=ids,
            embeddings=embeddings.tolist(),
            documents=texts,
            metadatas=metadatas,
        )
        return len(chunks)

    def remove_source(self, source: str) -> int:
        """Remove all chunks from a given source document.

        Args:
            source: The source identifier used during indexing.

        Returns:
            Number of chunks removed.
        """
        self._ensure_connected()
        results = self._collection.get(where={"source": source}, include=[])
        ids_to_delete = results["ids"]
        if ids_to_delete:
            self._collection.delete(ids=ids_to_delete)
        return len(ids_to_delete)

    # ------------------------------------------------------------------ #
    # Retrieval
    # ------------------------------------------------------------------ #

    def search(
        self,
        query: str,
        top_k: int = settings.retrieval_top_k,
        filter_category: Optional[str] = None,
    ) -> list[dict]:
        """Perform semantic similarity search.

        Args:
            query: The user query string.
            top_k: Maximum number of results to return.
            filter_category: Optional document category filter.

        Returns:
            List of result dicts, each with keys:
                - chunk_id, text, score, metadata
        """
        self._ensure_connected()
        encoder = get_encoder()

        query_embedding = encoder.encode_one(query)
        where = {"document_category": filter_category} if filter_category else None

        results = self._collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(top_k, self._collection.count() or 1),
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        output: list[dict] = []
        if not results["ids"] or not results["ids"][0]:
            return output

        for chunk_id, text, metadata, distance in zip(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            # ChromaDB cosine distance: 0 = identical, 2 = opposite
            # Convert to similarity score in [0, 1]
            similarity = float(1.0 - distance / 2.0)
            output.append({
                "chunk_id": chunk_id,
                "text": text,
                "score": similarity,
                "metadata": metadata,
                "retriever": "dense",
            })

        return output

    # ------------------------------------------------------------------ #
    # Utility
    # ------------------------------------------------------------------ #

    def count(self) -> int:
        """Return total number of indexed chunks."""
        self._ensure_connected()
        return self._collection.count()

    def list_sources(self) -> list[dict]:
        """Return a deduplicated list of indexed source documents with metadata."""
        self._ensure_connected()
        results = self._collection.get(include=["metadatas"])
        seen: dict[str, dict] = {}
        for meta in results["metadatas"]:
            source = meta.get("source", "unknown")
            if source not in seen:
                seen[source] = {
                    "source": source,
                    "document_category": meta.get("document_category", "Unknown"),
                    "total_chunks": int(meta.get("total_chunks", 0)),
                }
        return list(seen.values())

    def reset(self) -> None:
        """Delete and recreate the collection (use with caution)."""
        self._ensure_connected()
        self._client.delete_collection(self.collection_name)
        self._collection = None
        self._ensure_connected()


_dense_retriever: DenseRetriever | None = None


def get_dense_retriever() -> DenseRetriever:
    global _dense_retriever
    if _dense_retriever is None:
        _dense_retriever = DenseRetriever()
    return _dense_retriever
