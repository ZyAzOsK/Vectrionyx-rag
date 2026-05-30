"""
Text chunking engine.

Splits documents into overlapping chunks for indexing, preserving metadata
(source, document category, chunk index, unique ID) on each chunk.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Optional

from config import settings


@dataclass
class TextChunk:
    """A single chunk of text with associated metadata."""

    chunk_id: str          # Deterministic hash ID for deduplication
    text: str              # The chunk text
    source: str            # Originating filename or identifier
    chunk_index: int       # Position of this chunk within the source document
    total_chunks: int      # Total number of chunks from this source
    document_category: Optional[str] = None   # Classification result
    extra_metadata: dict = field(default_factory=dict)

    def to_chroma_metadata(self) -> dict:
        """Flatten to a ChromaDB-compatible metadata dict (string values only)."""
        meta = {
            "source": self.source,
            "chunk_index": str(self.chunk_index),
            "total_chunks": str(self.total_chunks),
            "document_category": self.document_category or "Unknown",
        }
        meta.update({k: str(v) for k, v in self.extra_metadata.items()})
        return meta


class RecursiveTextSplitter:
    """Splits text into overlapping chunks using a hierarchy of separators.

    The splitter tries each separator in order, falling back to the next one
    when the current separator produces chunks that are still too large.
    This ensures sentence and paragraph boundaries are respected when possible.
    """

    # Separator hierarchy: paragraphs -> sentences -> words -> characters
    DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

    def __init__(
        self,
        chunk_size: int = settings.chunk_size,
        chunk_overlap: int = settings.chunk_overlap,
        separators: Optional[list[str]] = None,
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or self.DEFAULT_SEPARATORS

    # ------------------------------------------------------------------ #
    # Public interface
    # ------------------------------------------------------------------ #

    def split(
        self,
        text: str,
        source: str,
        document_category: Optional[str] = None,
        extra_metadata: Optional[dict] = None,
    ) -> list[TextChunk]:
        """Split `text` into overlapping chunks with metadata attached.

        Args:
            text: The full document text.
            source: Identifier for the originating document (e.g., filename).
            document_category: Optional document category from the classifier.
            extra_metadata: Any additional key-value pairs to attach.

        Returns:
            List of TextChunk objects.
        """
        raw_chunks = self._split_text(text, self.separators)
        merged = self._merge_chunks(raw_chunks)

        total = len(merged)
        result: list[TextChunk] = []

        for idx, chunk_text in enumerate(merged):
            chunk_id = self._make_id(source, idx, chunk_text)
            result.append(
                TextChunk(
                    chunk_id=chunk_id,
                    text=chunk_text,
                    source=source,
                    chunk_index=idx,
                    total_chunks=total,
                    document_category=document_category,
                    extra_metadata=extra_metadata or {},
                )
            )

        return result

    # ------------------------------------------------------------------ #
    # Internal splitting logic
    # ------------------------------------------------------------------ #

    def _split_text(self, text: str, separators: list[str]) -> list[str]:
        """Recursively split text using the separator hierarchy."""
        final_chunks: list[str] = []
        separator = separators[-1]  # default fallback

        # Find the first separator that actually appears in the text
        for sep in separators:
            if sep == "" or sep in text:
                separator = sep
                break

        splits = re.split(re.escape(separator), text) if separator else list(text)
        splits = [s for s in splits if s.strip()]

        good: list[str] = []
        remaining_separators = separators[separators.index(separator) + 1:] or [""]

        for split in splits:
            if len(split) <= self.chunk_size:
                good.append(split)
            else:
                # Recurse with a finer-grained separator
                sub_chunks = self._split_text(split, remaining_separators)
                if good:
                    final_chunks.extend(self._merge_chunks(good))
                    good = []
                final_chunks.extend(sub_chunks)

        if good:
            final_chunks.extend(self._merge_chunks(good))

        return final_chunks

    def _merge_chunks(self, splits: list[str]) -> list[str]:
        """Merge small splits into chunks of at most chunk_size with overlap."""
        chunks: list[str] = []
        current_parts: list[str] = []
        current_len = 0

        for part in splits:
            part_len = len(part)
            # If adding this part would exceed chunk_size, flush current buffer
            if current_len + part_len > self.chunk_size and current_parts:
                chunk_text = " ".join(current_parts).strip()
                if chunk_text:
                    chunks.append(chunk_text)
                # Roll back overlap window
                overlap_chars = 0
                while current_parts and overlap_chars < self.chunk_overlap:
                    overlap_chars += len(current_parts[-1])
                    if overlap_chars < self.chunk_overlap:
                        current_parts.pop(0)
                    else:
                        break
                current_len = sum(len(p) for p in current_parts)

            current_parts.append(part)
            current_len += part_len

        if current_parts:
            chunk_text = " ".join(current_parts).strip()
            if chunk_text:
                chunks.append(chunk_text)

        return chunks

    @staticmethod
    def _make_id(source: str, index: int, text: str) -> str:
        """Generate a deterministic chunk ID from source + index + content hash."""
        digest = hashlib.sha256(f"{source}:{index}:{text[:64]}".encode()).hexdigest()[:12]
        return f"{source}_{index}_{digest}"
