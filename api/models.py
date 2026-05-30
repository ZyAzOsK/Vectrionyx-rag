"""
Pydantic request/response models for the FastAPI API.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Upload endpoint
# ---------------------------------------------------------------------------

class UploadResponse(BaseModel):
    source: str
    predicted_class: str
    confidence: float
    confidence_tier: str
    top_predictions: list[dict]
    requires_human_review: bool
    num_chunks: int
    latency_ms: float


# ---------------------------------------------------------------------------
# Query endpoint
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    filter_category: Optional[str] = Field(
        default=None,
        description="Restrict retrieval to documents of this category (optional).",
    )


class SourceCitationSchema(BaseModel):
    chunk_id: str
    text: str
    source: str
    document_category: str
    rerank_score: float
    retriever: str
    dense_rank: Optional[int]
    sparse_rank: Optional[int]


class PipelineMetricsSchema(BaseModel):
    retrieval_latency_ms: float
    rerank_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float
    num_candidates_retrieved: int
    num_candidates_reranked: int
    gate_decision: str
    gate_mean_score: float


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceCitationSchema]
    metrics: PipelineMetricsSchema
    generation_mode: str
    confidence_tier: str


# ---------------------------------------------------------------------------
# Documents list endpoint
# ---------------------------------------------------------------------------

class DocumentInfo(BaseModel):
    source: str
    document_category: str
    total_chunks: int


# ---------------------------------------------------------------------------
# Health endpoint
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    status: str
    dense_index_count: int
    sparse_index_count: int
    classifier_loaded: bool
    gemini_configured: bool
