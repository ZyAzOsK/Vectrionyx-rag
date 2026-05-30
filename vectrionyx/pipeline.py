"""
RAG pipeline orchestrator.

Wires all pipeline components together and exposes two high-level methods:
    - ingest(text, source):  Classify, chunk, and index a document.
    - query(question):       Run the full Corrective RAG pipeline end-to-end.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Optional

from config import settings
from vectrionyx.classifier.predictor import ClassificationResult, get_classifier
from vectrionyx.corrective.gate import CorrectiveGate, GateResult
from vectrionyx.embeddings.chunker import RecursiveTextSplitter, TextChunk
from vectrionyx.llm.generator import GenerationResult, get_generator
from vectrionyx.reranker.cross_encoder import get_reranker
from vectrionyx.retrieval.dense_retriever import get_dense_retriever
from vectrionyx.retrieval.hybrid_retriever import HybridRetriever
from vectrionyx.retrieval.sparse_retriever import get_sparse_retriever

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Response dataclasses
# ---------------------------------------------------------------------------

@dataclass
class IngestResult:
    """Result of ingesting (indexing) a document."""

    source: str
    classification: ClassificationResult
    num_chunks: int
    latency_ms: float


@dataclass
class SourceCitation:
    """A cited source chunk in the query response."""

    chunk_id: str
    text: str
    source: str
    document_category: str
    rerank_score: float
    retriever: str          # dense / sparse / both
    dense_rank: Optional[int]
    sparse_rank: Optional[int]


@dataclass
class PipelineMetrics:
    """Per-stage latency and statistics for observability."""

    retrieval_latency_ms: float
    rerank_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float
    num_candidates_retrieved: int
    num_candidates_reranked: int
    gate_decision: str
    gate_mean_score: float


@dataclass
class QueryResponse:
    """Complete response from the RAG pipeline."""

    question: str
    answer: str
    sources: list[SourceCitation]
    metrics: PipelineMetrics
    generation_mode: str     # gemini / mock / gated_fallback
    confidence_tier: str     # derived from gate decision


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

class VectrionyxPipeline:
    """End-to-end Adaptive Corrective RAG pipeline."""

    def __init__(self) -> None:
        self._chunker = RecursiveTextSplitter()
        self._gate = CorrectiveGate()

        # Singletons — lazily loaded on first call
        self._dense = get_dense_retriever()
        self._sparse = get_sparse_retriever()
        self._hybrid = HybridRetriever(self._dense, self._sparse)

    # ------------------------------------------------------------------ #
    # Document ingestion
    # ------------------------------------------------------------------ #

    def ingest(self, text: str, source: str) -> IngestResult:
        """Classify, chunk, and index a document.

        Args:
            text: Raw document text.
            source: A unique identifier for this document (e.g., filename).

        Returns:
            IngestResult with classification and indexing statistics.
        """
        t0 = time.perf_counter()

        # Stage 1: Classify the document
        classifier = get_classifier()
        classification = classifier.predict(text)
        logger.info(
            "Classified '%s' as '%s' (confidence=%.3f, tier=%s)",
            source,
            classification.predicted_class,
            classification.confidence,
            classification.confidence_tier.value,
        )

        # Stage 2: Chunk the document
        chunks: list[TextChunk] = self._chunker.split(
            text=text,
            source=source,
            document_category=classification.predicted_class,
        )
        logger.info("Split '%s' into %d chunks", source, len(chunks))

        # Stage 3: Index into both dense (ChromaDB) and sparse (BM25)
        self._dense.add_chunks(chunks)
        self._sparse.add_chunks(chunks)

        elapsed_ms = (time.perf_counter() - t0) * 1000
        logger.info("Ingested '%s' in %.1f ms", source, elapsed_ms)

        return IngestResult(
            source=source,
            classification=classification,
            num_chunks=len(chunks),
            latency_ms=elapsed_ms,
        )

    # ------------------------------------------------------------------ #
    # Query (full RAG pipeline)
    # ------------------------------------------------------------------ #

    def query(
        self,
        question: str,
        filter_category: Optional[str] = None,
    ) -> QueryResponse:
        """Run the full Corrective RAG pipeline.

        Pipeline stages:
            1. Hybrid retrieval (dense + sparse -> RRF fusion)
            2. Cross-encoder reranking
            3. Corrective RAG gate (relevance scoring)
            4. LLM generation (or graceful fallback)

        Args:
            question: The user's natural-language question.
            filter_category: Optionally restrict retrieval to one document category.

        Returns:
            QueryResponse with answer, source citations, and pipeline metrics.
        """
        total_start = time.perf_counter()

        # ---- Stage 1: Hybrid retrieval ---- #
        t1 = time.perf_counter()
        candidates = self._hybrid.search(
            query=question,
            top_k=settings.retrieval_top_k,
            filter_category=filter_category,
        )
        retrieval_ms = (time.perf_counter() - t1) * 1000
        logger.info(
            "Hybrid retrieval: %d candidates in %.1f ms", len(candidates), retrieval_ms
        )

        # ---- Stage 2: Cross-encoder reranking ---- #
        t2 = time.perf_counter()
        reranker = get_reranker()
        reranked = reranker.rerank(
            query=question,
            candidates=candidates,
            top_k=settings.rerank_top_k,
        )
        rerank_ms = (time.perf_counter() - t2) * 1000
        logger.info(
            "Reranked to %d candidates in %.1f ms", len(reranked), rerank_ms
        )

        # ---- Stage 3: Corrective gate ---- #
        gate_result: GateResult = self._gate.evaluate(reranked)

        # ---- Stage 4: LLM generation ---- #
        t3 = time.perf_counter()
        generator = get_generator()
        generation: GenerationResult = generator.generate(
            query=question,
            reranked_chunks=reranked,
            gate_result=gate_result,
        )
        generation_ms = (time.perf_counter() - t3) * 1000

        total_ms = (time.perf_counter() - total_start) * 1000

        # ---- Assemble response ---- #
        sources = [
            SourceCitation(
                chunk_id=c["chunk_id"],
                text=c["text"],
                source=c.get("metadata", {}).get("source", "unknown"),
                document_category=c.get("metadata", {}).get("document_category", "Unknown"),
                rerank_score=c.get("rerank_score", 0.0),
                retriever=c.get("retriever", "unknown"),
                dense_rank=c.get("dense_rank"),
                sparse_rank=c.get("sparse_rank"),
            )
            for c in reranked
        ]

        # Map gate decision to a user-friendly confidence tier
        confidence_tier = {
            "correct": "high",
            "ambiguous": "medium",
            "incorrect": "low",
        }.get(gate_result.decision.value, "unknown")

        metrics = PipelineMetrics(
            retrieval_latency_ms=retrieval_ms,
            rerank_latency_ms=rerank_ms,
            generation_latency_ms=generation_ms,
            total_latency_ms=total_ms,
            num_candidates_retrieved=len(candidates),
            num_candidates_reranked=len(reranked),
            gate_decision=gate_result.decision.value,
            gate_mean_score=gate_result.mean_relevance_score,
        )

        return QueryResponse(
            question=question,
            answer=generation.answer,
            sources=sources,
            metrics=metrics,
            generation_mode=generation.mode,
            confidence_tier=confidence_tier,
        )

    # ------------------------------------------------------------------ #
    # Utility
    # ------------------------------------------------------------------ #

    def list_documents(self) -> list[dict]:
        """Return all indexed documents with their metadata."""
        return self._dense.list_sources()

    def remove_document(self, source: str) -> dict:
        """Remove a document from both indexes."""
        dense_removed = self._dense.remove_source(source)
        sparse_removed = self._sparse.remove_source(source)
        return {
            "source": source,
            "dense_chunks_removed": dense_removed,
            "sparse_chunks_removed": sparse_removed,
        }

    def health(self) -> dict:
        """Return component health and index statistics."""
        return {
            "dense_index_count": self._dense.count(),
            "sparse_index_count": self._sparse.count(),
        }


# Module-level pipeline singleton
_pipeline: VectrionyxPipeline | None = None


def get_pipeline() -> VectrionyxPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = VectrionyxPipeline()
    return _pipeline
