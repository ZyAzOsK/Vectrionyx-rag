"""
Hybrid retriever using Reciprocal Rank Fusion (RRF).

Combines results from the dense (ChromaDB) and sparse (BM25) retrievers
by merging their ranked lists using RRF, which avoids score normalization
issues by working purely on rank positions.

RRF Formula: score(d) = sum(1 / (k + rank_i(d))) for each retriever i
where k=60 is the standard RRF constant that prevents high-rank documents
from dominating when their ranks differ slightly.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

from config import settings
from vectrionyx.retrieval.dense_retriever import DenseRetriever
from vectrionyx.retrieval.sparse_retriever import SparseRetriever


class HybridRetriever:
    """Fuses dense and sparse retrieval results via Reciprocal Rank Fusion."""

    def __init__(
        self,
        dense: DenseRetriever,
        sparse: SparseRetriever,
        rrf_k: int = settings.rrf_k,
    ) -> None:
        self.dense = dense
        self.sparse = sparse
        self.rrf_k = rrf_k

    def search(
        self,
        query: str,
        top_k: int = settings.retrieval_top_k,
        filter_category: Optional[str] = None,
    ) -> list[dict]:
        """Perform hybrid retrieval and return RRF-fused results.

        Runs dense and sparse search concurrently, then fuses the ranked lists.

        Args:
            query: The user query string.
            top_k: Number of results to return after fusion.
            filter_category: Optional category filter applied to both retrievers.

        Returns:
            List of result dicts sorted by RRF score (descending). Each dict has:
                chunk_id, text, score (RRF), metadata, retriever (which found it),
                dense_rank, sparse_rank.
        """
        # Run both retrievers concurrently to minimize latency
        dense_results: list[dict] = []
        sparse_results: list[dict] = []

        with ThreadPoolExecutor(max_workers=2) as executor:
            future_dense = executor.submit(
                self.dense.search, query, top_k, filter_category
            )
            future_sparse = executor.submit(
                self.sparse.search, query, top_k, filter_category
            )
            for future in as_completed([future_dense, future_sparse]):
                if future is future_dense:
                    dense_results = future.result()
                else:
                    sparse_results = future.result()

        return self._reciprocal_rank_fusion(dense_results, sparse_results, top_k)

    def _reciprocal_rank_fusion(
        self,
        dense_results: list[dict],
        sparse_results: list[dict],
        top_k: int,
    ) -> list[dict]:
        """Merge ranked lists using RRF.

        Args:
            dense_results: Ranked results from the dense retriever.
            sparse_results: Ranked results from the sparse retriever.
            top_k: Number of final results to return.

        Returns:
            Merged, re-ranked list of result dicts.
        """
        # Build lookup tables keyed by chunk_id
        dense_by_id = {r["chunk_id"]: (rank + 1, r) for rank, r in enumerate(dense_results)}
        sparse_by_id = {r["chunk_id"]: (rank + 1, r) for rank, r in enumerate(sparse_results)}

        all_ids = set(dense_by_id) | set(sparse_by_id)
        fused: list[dict] = []

        for chunk_id in all_ids:
            dense_rank = dense_by_id[chunk_id][0] if chunk_id in dense_by_id else None
            sparse_rank = sparse_by_id[chunk_id][0] if chunk_id in sparse_by_id else None

            rrf_score = 0.0
            if dense_rank is not None:
                rrf_score += 1.0 / (self.rrf_k + dense_rank)
            if sparse_rank is not None:
                rrf_score += 1.0 / (self.rrf_k + sparse_rank)

            # Prefer the dense result dict if available (richer metadata), else sparse
            base_result = (
                dense_by_id[chunk_id][1]
                if chunk_id in dense_by_id
                else sparse_by_id[chunk_id][1]
            )

            # Determine which retriever(s) contributed this result
            if dense_rank is not None and sparse_rank is not None:
                retriever_label = "both"
            elif dense_rank is not None:
                retriever_label = "dense"
            else:
                retriever_label = "sparse"

            # Preserve the original dense cosine similarity score.
            # The cross-encoder reranker overwrites "score" with its own signal, so we
            # store the dense retrieval score separately for use in the corrective gate.
            dense_score = dense_by_id[chunk_id][1].get("score", 0.0) if chunk_id in dense_by_id else 0.0

            fused.append({
                **base_result,
                "score": rrf_score,
                "retriever": retriever_label,
                "dense_rank": dense_rank,
                "sparse_rank": sparse_rank,
                "dense_score": dense_score,
            })

        fused.sort(key=lambda x: x["score"], reverse=True)
        return fused[:top_k]
