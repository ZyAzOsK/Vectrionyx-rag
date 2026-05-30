"""
Central configuration for Vectrionyx RAG.

All tunable parameters live here. Import `settings` anywhere in the project.
"""

from __future__ import annotations

import os
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT_DIR = Path(__file__).parent


class Settings(BaseSettings):
    """Application-wide settings loaded from environment variables and .env file."""

    model_config = SettingsConfigDict(
        env_file=ROOT_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ------------------------------------------------------------------ #
    # LLM
    # ------------------------------------------------------------------ #
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.0-flash"

    # ------------------------------------------------------------------ #
    # Embedding model (SentenceTransformer / PyTorch)
    # ------------------------------------------------------------------ #
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_dim: int = 384

    # ------------------------------------------------------------------ #
    # Cross-encoder reranker (PyTorch)
    # ------------------------------------------------------------------ #
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # ------------------------------------------------------------------ #
    # Text chunking
    # ------------------------------------------------------------------ #
    chunk_size: int = 512
    chunk_overlap: int = 64

    # ------------------------------------------------------------------ #
    # Retrieval
    # ------------------------------------------------------------------ #
    retrieval_top_k: int = 50     # candidates per retriever before fusion
    rerank_top_k: int = 10        # candidates passed to the LLM after reranking
    rrf_k: int = 60               # RRF constant (standard value)

    # ------------------------------------------------------------------ #
    # Corrective RAG gate thresholds (cross-encoder relevance scores)
    # ------------------------------------------------------------------ #
    relevance_threshold_high: float = 0.40   # above this: context is reliable
    relevance_threshold_low: float = 0.15    # below this: context is discarded


    # ------------------------------------------------------------------ #
    # Classifier
    # ------------------------------------------------------------------ #
    classifier_confidence_high: float = 0.85
    classifier_confidence_low: float = 0.50

    # ------------------------------------------------------------------ #
    # Paths
    # ------------------------------------------------------------------ #
    chroma_db_path: str = str(ROOT_DIR / "chroma_db")
    chroma_collection: str = "vectrionyx_docs"
    models_dir: str = str(ROOT_DIR / "models")
    classifier_path: str = str(ROOT_DIR / "models" / "classifier.pkl")

    # ------------------------------------------------------------------ #
    # API server
    # ------------------------------------------------------------------ #
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # ------------------------------------------------------------------ #
    # Device (CPU-only for Intel Arc integrated GPU)
    # ------------------------------------------------------------------ #
    device: str = "cpu"


settings = Settings()

# Ensure required directories exist at import time
os.makedirs(settings.models_dir, exist_ok=True)
os.makedirs(settings.chroma_db_path, exist_ok=True)
