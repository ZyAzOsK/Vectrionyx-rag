"""
FastAPI application for Vectrionyx RAG.

Endpoints:
    POST  /api/upload      Upload and index a document
    POST  /api/query       Query the RAG pipeline
    GET   /api/documents   List all indexed documents
    DELETE /api/documents/{source}  Remove a document
    GET   /api/health      Health check with model status
"""

from __future__ import annotations

import logging

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from api.models import (
    DocumentInfo,
    HealthResponse,
    PipelineMetricsSchema,
    QueryRequest,
    QueryResponse,
    SourceCitationSchema,
    UploadResponse,
)
from config import settings
from vectrionyx.pipeline import QueryResponse as PipelineQueryResponse
from vectrionyx.pipeline import get_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Vectrionyx RAG",
    description=(
        "Adaptive Corrective RAG engine with hybrid search, "
        "cross-encoder reranking, and confidence-aware document classification."
    ),
    version="0.1.0",
)

# Allow Streamlit dashboard (running on :8501) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Upload endpoint
# ---------------------------------------------------------------------------

@app.post("/api/upload", response_model=UploadResponse, tags=["Documents"])
async def upload_document(
    file: UploadFile = File(..., description="Plain-text document to index (.txt)"),
    source_name: str = Form(
        default="",
        description="Optional display name for the document. Defaults to filename.",
    ),
) -> UploadResponse:
    """Upload a plain-text document, classify it, chunk it, and index it.

    The document is processed through:
        1. Confidence-aware classification (scikit-learn)
        2. Recursive text chunking
        3. Dense indexing (SentenceTransformer -> ChromaDB)
        4. Sparse indexing (BM25)
    """
    raw = await file.read()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(
            status_code=400,
            detail="File must be UTF-8 encoded plain text.",
        )

    if not text.strip():
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    source = source_name.strip() or (file.filename or "unknown_document")
    logger.info("Received upload: '%s' (%d bytes)", source, len(raw))

    pipeline = get_pipeline()
    result = pipeline.ingest(text=text, source=source)

    return UploadResponse(
        source=result.source,
        predicted_class=result.classification.predicted_class,
        confidence=result.classification.confidence,
        confidence_tier=result.classification.confidence_tier.value,
        top_predictions=result.classification.top_predictions,
        requires_human_review=result.classification.requires_human_review,
        num_chunks=result.num_chunks,
        latency_ms=result.latency_ms,
    )


# ---------------------------------------------------------------------------
# Query endpoint
# ---------------------------------------------------------------------------

@app.post("/api/query", response_model=QueryResponse, tags=["Query"])
async def query_documents(body: QueryRequest) -> QueryResponse:
    """Query the indexed documents using the full Corrective RAG pipeline.

    Pipeline stages:
        1. Hybrid retrieval (dense + BM25 -> RRF fusion)
        2. Cross-encoder reranking (PyTorch)
        3. Corrective RAG gate (relevance quality check)
        4. LLM generation (Gemini or mock)
    """
    pipeline = get_pipeline()

    if pipeline.health()["dense_index_count"] == 0:
        raise HTTPException(
            status_code=422,
            detail="No documents are indexed. Upload at least one document first.",
        )

    logger.info("Query received: '%s'", body.question[:80])
    result: PipelineQueryResponse = pipeline.query(
        question=body.question,
        filter_category=body.filter_category,
    )

    return QueryResponse(
        question=result.question,
        answer=result.answer,
        sources=[
            SourceCitationSchema(
                chunk_id=s.chunk_id,
                text=s.text,
                source=s.source,
                document_category=s.document_category,
                rerank_score=s.rerank_score,
                retriever=s.retriever,
                dense_rank=s.dense_rank,
                sparse_rank=s.sparse_rank,
            )
            for s in result.sources
        ],
        metrics=PipelineMetricsSchema(
            retrieval_latency_ms=result.metrics.retrieval_latency_ms,
            rerank_latency_ms=result.metrics.rerank_latency_ms,
            generation_latency_ms=result.metrics.generation_latency_ms,
            total_latency_ms=result.metrics.total_latency_ms,
            num_candidates_retrieved=result.metrics.num_candidates_retrieved,
            num_candidates_reranked=result.metrics.num_candidates_reranked,
            gate_decision=result.metrics.gate_decision,
            gate_mean_score=result.metrics.gate_mean_score,
        ),
        generation_mode=result.generation_mode,
        confidence_tier=result.confidence_tier,
    )


# ---------------------------------------------------------------------------
# Documents list endpoint
# ---------------------------------------------------------------------------

@app.get("/api/documents", response_model=list[DocumentInfo], tags=["Documents"])
async def list_documents() -> list[DocumentInfo]:
    """Return all indexed documents with their classification metadata."""
    pipeline = get_pipeline()
    docs = pipeline.list_documents()
    return [
        DocumentInfo(
            source=d["source"],
            document_category=d["document_category"],
            total_chunks=int(d.get("total_chunks", 0)),
        )
        for d in docs
    ]


@app.delete("/api/documents/{source}", tags=["Documents"])
async def remove_document(source: str) -> dict:
    """Remove a document from both the dense and sparse indexes."""
    pipeline = get_pipeline()
    result = pipeline.remove_document(source)
    logger.info("Removed document '%s'", source)
    return result


# ---------------------------------------------------------------------------
# Health endpoint
# ---------------------------------------------------------------------------

@app.get("/api/health", response_model=HealthResponse, tags=["System"])
async def health_check() -> HealthResponse:
    """Return service health and index statistics."""
    pipeline = get_pipeline()
    stats = pipeline.health()

    from vectrionyx.classifier.predictor import get_classifier
    try:
        clf = get_classifier()
        classifier_loaded = clf.is_loaded
    except FileNotFoundError:
        classifier_loaded = False

    return HealthResponse(
        status="ok",
        dense_index_count=stats["dense_index_count"],
        sparse_index_count=stats["sparse_index_count"],
        classifier_loaded=classifier_loaded,
        gemini_configured=bool(settings.gemini_api_key),
    )
