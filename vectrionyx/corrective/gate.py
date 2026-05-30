"""
Corrective RAG gate.

Evaluates the quality of retrieved context BEFORE passing it to the LLM.
This prevents the model from hallucinating answers when the retrieved
documents are not actually relevant to the user's query.

Decision logic based on mean rerank_score from the cross-encoder:
    CORRECT  (score >= threshold_high): Context is reliable, proceed normally.
    AMBIGUOUS (threshold_low <= score < threshold_high): Context is partial,
              proceed but append uncertainty disclaimer.
    INCORRECT (score < threshold_low): Context is irrelevant, discard it
              and return a graceful "cannot answer" response.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np

from config import settings

logger = logging.getLogger(__name__)


class GateDecision(str, Enum):
    CORRECT = "correct"
    AMBIGUOUS = "ambiguous"
    INCORRECT = "incorrect"


@dataclass
class GateResult:
    """Output from the corrective gate evaluation."""

    decision: GateDecision
    mean_relevance_score: float
    min_relevance_score: float
    max_relevance_score: float
    num_chunks_evaluated: int
    should_proceed: bool         # True if we should call the LLM
    disclaimer: Optional[str]    # Appended to the LLM prompt when AMBIGUOUS


class CorrectiveGate:
    """Evaluates retrieval quality and decides whether to proceed with LLM generation.

    The gate uses the rerank_scores attached by the cross-encoder to compute
    aggregate statistics and classify the retrieval quality into three tiers.
    """

    def __init__(
        self,
        threshold_high: float = settings.relevance_threshold_high,
        threshold_low: float = settings.relevance_threshold_low,
    ) -> None:
        self.threshold_high = threshold_high
        self.threshold_low = threshold_low

    def evaluate(self, reranked_chunks: list[dict]) -> GateResult:
        """Evaluate the relevance of retrieved chunks.

        Uses the maximum rerank score of the top-3 chunks (not mean of all)
        because a single highly relevant chunk is sufficient evidence to
        proceed with LLM generation. The mean is fragile when the corpus
        contains many off-topic chunks that dilute the average.

        As a secondary signal, falls back to the raw hybrid retrieval score
        (RRF-based) if all rerank scores are near zero — this handles
        structured documents (invoices, tables) where cross-encoder logits
        are uniformly low but retrieval still found relevant passages.

        Args:
            reranked_chunks: List of result dicts from the cross-encoder reranker.
                             Each must have a "rerank_score" field.

        Returns:
            GateResult describing the decision and aggregate statistics.
        """
        if not reranked_chunks:
            logger.warning("Corrective gate: no chunks provided — marking INCORRECT")
            return GateResult(
                decision=GateDecision.INCORRECT,
                mean_relevance_score=0.0,
                min_relevance_score=0.0,
                max_relevance_score=0.0,
                num_chunks_evaluated=0,
                should_proceed=False,
                disclaimer=None,
            )

        top_n = min(3, len(reranked_chunks))
        dense_scores  = np.array([c.get("dense_score",  0.0) for c in reranked_chunks[:top_n]])
        rerank_scores = np.array([c.get("rerank_score", 0.0) for c in reranked_chunks[:top_n]])
        
        min_score = float(rerank_scores.min())
        max_score = float(rerank_scores.max())

        # Effective signal: max across both dense cosine similarity and cross-encoder score
        # for the top-3 reranked chunks.
        #
        # Why two signals?
        #   - Cross-encoder (ms-marco): high precision on natural language, but gives
        #     near-zero scores on structured documents (invoices, contracts, medical forms).
        #   - Dense cosine similarity (all-MiniLM-L6-v2): robust semantic matching across
        #     all document types, consistently separates on-topic from off-topic queries.
        #
        # Taking the max means a single strong signal from either source is enough to proceed.
        top_n = min(3, len(reranked_chunks))
        dense_scores  = np.array([c.get("dense_score",  0.0) for c in reranked_chunks[:top_n]])
        rerank_scores = np.array([c.get("rerank_score", 0.0) for c in reranked_chunks[:top_n]])
        effective_score = float(max(dense_scores.max(), rerank_scores.max()))

        if effective_score >= self.threshold_high:
            decision = GateDecision.CORRECT
            should_proceed = True
            disclaimer = None
            logger.info(
                "Corrective gate: CORRECT (top3_max=%.4f >= %.3f)",
                effective_score, self.threshold_high,
            )
        elif effective_score >= self.threshold_low:
            decision = GateDecision.AMBIGUOUS
            should_proceed = True
            disclaimer = (
                "Note: The retrieved context has moderate relevance to this query. "
                "The answer below may be incomplete or partially accurate. "
                "Verify critical details against source documents."
            )
            logger.info(
                "Corrective gate: AMBIGUOUS (top3_max=%.4f, range=[%.4f, %.4f])",
                effective_score, min_score, max_score,
            )
        else:
            decision = GateDecision.INCORRECT
            should_proceed = False
            disclaimer = None
            logger.warning(
                "Corrective gate: INCORRECT (top3_max=%.4f < %.3f) — aborting LLM call",
                effective_score, self.threshold_low,
            )


        return GateResult(
            decision=decision,
            mean_relevance_score=effective_score,
            min_relevance_score=min_score,
            max_relevance_score=max_score,
            num_chunks_evaluated=len(reranked_chunks),
            should_proceed=should_proceed,
            disclaimer=disclaimer,
        )

