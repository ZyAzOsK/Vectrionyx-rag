# Vectrionyx RAG

An adaptive corrective Retrieval-Augmented Generation (RAG) engine for intelligent document classification and question answering.

## Architecture

```
Document Upload
    |
    v
[Stage 1] Classification (scikit-learn)
    |
    v
[Stage 2] Dual Indexing
    |-- Dense Index (SentenceTransformer -> ChromaDB)
    `-- Sparse Index (BM25)

User Query
    |
    v
[Stage 3] Hybrid Retrieval
    |-- Dense Search (top-50)
    |-- BM25 Search (top-50)
    `-- Reciprocal Rank Fusion
    |
    v
[Stage 4] Cross-Encoder Reranking (PyTorch)
    |
    v
[Stage 5] Corrective RAG Gate
    |-- Relevant  -> LLM Generation (Gemini)
    `-- Irrelevant -> Low-confidence fallback response
    |
    v
Structured Response with source citations
```

## What Makes This Different

| Feature | Standard RAG | Vectrionyx RAG |
|---|---|---|
| Retrieval | Single vector search | Hybrid BM25 + dense with RRF fusion |
| Ranking | None | Cross-encoder reranking (PyTorch) |
| Quality control | None | Corrective RAG gate with relevance scoring |
| Classification | TF-IDF + LogReg | Confidence-aware classifier with uncertainty routing |
| Frontend | None | Streamlit dashboard with retrieval visualization |

## Tech Stack

- **Python 3.10+**
- **PyTorch** — SentenceTransformer embeddings, cross-encoder reranking
- **scikit-learn** — Document classification pipeline with calibrated probabilities
- **ChromaDB** — Dense vector store
- **rank-bm25** — Sparse keyword retrieval
- **Google Gemini** (`gemini-2.0-flash`) — LLM generation
- **FastAPI** — REST API
- **Streamlit** — Interactive dashboard
- **Docker Compose** — Deployment

## Quick Start

### 1. Install dependencies

```bash
pip install -e .
```

### 2. Configure environment

```bash
cp .env.example .env
# Add your GEMINI_API_KEY to .env
```

### 3. Train the document classifier

```bash
python -m vectrionyx.classifier.train
```

### 4. Start the API server

```bash
uvicorn api.main:app --reload --port 8000
```

### 5. Start the dashboard (separate terminal)

```bash
streamlit run dashboard/app.py
```

### 6. Or run everything with Docker (Recommended)

The Docker deployment is explicitly optimized for Intel Arc / CPU-only environments, utilizing lightweight PyTorch wheels for a rapid <4 min build.

```bash
docker-compose up --build
```

> **Note on API Keys:** If you do not provide a `GEMINI_API_KEY` in your `.env` file (or if your key hits a rate limit), the pipeline will gracefully fall back to a **Mock LLM**. The mock generator will still run the entire retrieval, reranking, and corrective gate pipeline, allowing you to fully demonstrate the system's capabilities offline!

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/upload` | Upload and index a document |
| POST | `/api/query` | Query the RAG pipeline |
| GET | `/api/documents` | List all indexed documents |
| GET | `/api/health` | Health check with model status |

## Project Structure

```
Vectrionyx-rag/
├── api/                    # FastAPI application
│   ├── main.py
│   └── models.py
├── vectrionyx/             # Core ML pipeline
│   ├── pipeline.py         # Master RAG orchestrator
│   ├── classifier/         # scikit-learn classification
│   ├── embeddings/         # PyTorch-backed encoding
│   ├── retrieval/          # Hybrid search (dense + sparse)
│   ├── reranker/           # Cross-encoder reranking
│   ├── corrective/         # Quality gate
│   └── llm/                # LLM generation
├── dashboard/              # Streamlit UI
├── data/                   # Sample documents
├── models/                 # Saved model artifacts
├── config.py               # Centralized settings
├── pyproject.toml
├── Dockerfile
└── docker-compose.yml
```
