"""
Streamlit dashboard for Vectrionyx RAG.

Provides an interactive interface for:
    - Uploading documents with live classification display
    - Querying the RAG pipeline with a chat-style UI
    - Visualizing retrieval provenance (which retriever found each chunk)
    - Monitoring pipeline stage latencies
    - Browsing the document library
"""

from __future__ import annotations

import time
from io import BytesIO

import os
import requests
import streamlit as st

API_BASE = os.getenv("API_BASE", "http://localhost:8000")

st.set_page_config(
    page_title="Vectrionyx RAG",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid #2a2a4a;
        border-radius: 12px;
        padding: 16px 20px;
        margin: 4px 0;
    }

    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #7c83fd;
    }

    .metric-label {
        font-size: 0.78rem;
        color: #8888aa;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }

    .confidence-high   { color: #4ade80; font-weight: 600; }
    .confidence-medium { color: #facc15; font-weight: 600; }
    .confidence-low    { color: #f87171; font-weight: 600; }

    .gate-correct   { background: #14532d22; border: 1px solid #4ade80; border-radius: 8px; padding: 10px 14px; }
    .gate-ambiguous { background: #71450022; border: 1px solid #facc15; border-radius: 8px; padding: 10px 14px; }
    .gate-incorrect { background: #7f1d1d22; border: 1px solid #f87171; border-radius: 8px; padding: 10px 14px; }

    .source-card {
        background: #12121f;
        border: 1px solid #2a2a4a;
        border-radius: 10px;
        padding: 14px;
        margin: 6px 0;
    }

    .retriever-both   { color: #818cf8; }
    .retriever-dense  { color: #38bdf8; }
    .retriever-sparse { color: #fb923c; }

    .stTextArea textarea {
        background: #0f0f1f;
        color: #e2e8f0;
        border: 1px solid #2a2a4a;
        border-radius: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "last_response" not in st.session_state:
    st.session_state.last_response = None


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _api_get(path: str) -> dict | list | None:
    try:
        r = requests.get(f"{API_BASE}{path}", timeout=10)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        st.error("Cannot reach the API server at localhost:8000. Start it with: uvicorn api.main:app --reload")
        return None
    except Exception as exc:
        st.error(f"API error: {exc}")
        return None


def _api_post(path: str, **kwargs) -> dict | None:
    try:
        r = requests.post(f"{API_BASE}{path}", timeout=120, **kwargs)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        st.error("Cannot reach the API server at localhost:8000.")
        return None
    except Exception as exc:
        st.error(f"API error: {exc}")
        return None


def _confidence_badge(tier: str) -> str:
    cls = f"confidence-{tier.lower()}"
    return f'<span class="{cls}">{tier.upper()}</span>'


def _retriever_badge(retriever: str) -> str:
    cls = f"retriever-{retriever.lower()}"
    label = {"both": "DENSE + BM25", "dense": "DENSE", "sparse": "BM25"}.get(
        retriever, retriever.upper()
    )
    return f'<span class="{cls}">{label}</span>'


def _score_bar(score: float, max_val: float = 1.0) -> str:
    pct = min(100, int((score / max(max_val, 0.001)) * 100))
    color = "#4ade80" if score >= 0.7 else "#facc15" if score >= 0.3 else "#f87171"
    return (
        f'<div style="background:#1a1a2e;border-radius:4px;height:6px;width:100%">'
        f'<div style="background:{color};width:{pct}%;height:6px;border-radius:4px"></div>'
        f'</div>'
    )


# ---------------------------------------------------------------------------
# Sidebar — health + document library
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("## Vectrionyx RAG")
    st.markdown("*Adaptive Corrective RAG Engine*")
    st.divider()

    health = _api_get("/api/health")
    if health:
        status_color = "#4ade80" if health.get("status") == "ok" else "#f87171"
        st.markdown(
            f'<span style="color:{status_color};font-weight:600">&#9679; API Online</span>',
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns(2)
        c1.metric("Dense Index", health.get("dense_index_count", 0))
        c2.metric("BM25 Index", health.get("sparse_index_count", 0))

        clf_status = "Loaded" if health.get("classifier_loaded") else "Not loaded"
        gemini_status = "Configured" if health.get("gemini_configured") else "Mock mode"
        st.caption(f"Classifier: {clf_status} | LLM: {gemini_status}")

    st.divider()
    st.markdown("### Document Library")

    docs = _api_get("/api/documents")
    if docs:
        for doc in docs:
            with st.expander(f"{doc['source']}", expanded=False):
                st.caption(f"Category: **{doc['document_category']}**")
                st.caption(f"Chunks: {doc['total_chunks']}")
                if st.button("Remove", key=f"del_{doc['source']}"):
                    try:
                        requests.delete(
                            f"{API_BASE}/api/documents/{doc['source']}", timeout=10
                        )
                        st.rerun()
                    except Exception:
                        st.error("Failed to remove document.")
    elif docs is not None:
        st.caption("No documents indexed yet.")


# ---------------------------------------------------------------------------
# Main area — tabs
# ---------------------------------------------------------------------------

tab_upload, tab_query = st.tabs(["Upload Document", "Query"])


# ============================================================
# Tab 1: Upload
# ============================================================

with tab_upload:
    st.markdown("### Upload a Document")
    st.markdown(
        "Upload a plain-text (.txt) file. The system will classify it, chunk it, "
        "and index it into both the dense vector store and BM25 index."
    )

    col_form, col_result = st.columns([1, 1], gap="large")

    with col_form:
        uploaded_file = st.file_uploader(
            "Select a .txt file",
            type=["txt"],
            label_visibility="collapsed",
        )
        custom_name = st.text_input(
            "Source name (optional)",
            placeholder="e.g. Q3-Invoice-2024.txt",
        )
        upload_btn = st.button("Index Document", type="primary", use_container_width=True)

    if upload_btn and uploaded_file:
        with col_result:
            with st.spinner("Classifying and indexing..."):
                content = uploaded_file.read()
                response = _api_post(
                    "/api/upload",
                    files={"file": (uploaded_file.name, BytesIO(content), "text/plain")},
                    data={"source_name": custom_name or ""},
                )

            if response:
                tier = response["confidence_tier"]
                tier_cls = f"confidence-{tier.lower()}"
                st.success(f"Indexed **{response['source']}** successfully")

                st.markdown(f"**Category:** {response['predicted_class']}")
                st.markdown(
                    f"**Confidence:** <span class='{tier_cls}'>"
                    f"{response['confidence']:.1%} ({tier.upper()})</span>",
                    unsafe_allow_html=True,
                )

                if response["requires_human_review"]:
                    st.warning("Low confidence — consider manual review.")

                st.markdown(f"**Chunks created:** {response['num_chunks']}")
                st.markdown(f"**Latency:** {response['latency_ms']:.0f} ms")

                st.markdown("**Top predictions:**")
                for pred in response["top_predictions"]:
                    pct = pred["probability"]
                    st.markdown(
                        f"- {pred['class']}: {pct:.1%} "
                        + _score_bar(pct),
                        unsafe_allow_html=True,
                    )


# ============================================================
# Tab 2: Query
# ============================================================

with tab_query:
    st.markdown("### Query Your Documents")

    col_input, col_options = st.columns([3, 1])

    with col_input:
        question = st.text_area(
            "Ask a question",
            placeholder="e.g. What is the total amount due on the invoice?",
            height=100,
            label_visibility="collapsed",
        )

    with col_options:
        docs_for_filter = _api_get("/api/documents") or []
        categories = sorted({d["document_category"] for d in docs_for_filter})
        filter_cat = st.selectbox(
            "Filter by category",
            options=["All categories"] + categories,
        )
        query_btn = st.button("Submit Query", type="primary", use_container_width=True)

    if query_btn and question.strip():
        selected_cat = None if filter_cat == "All categories" else filter_cat

        with st.spinner("Running retrieval pipeline..."):
            response = _api_post(
                "/api/query",
                json={"question": question, "filter_category": selected_cat},
            )

        if response:
            st.session_state.last_response = response
            st.session_state.chat_history.append(
                {"question": question, "answer": response["answer"]}
            )

    # Display last response
    if st.session_state.last_response:
        resp = st.session_state.last_response
        metrics = resp["metrics"]

        # Answer
        st.markdown("#### Answer")
        gate = metrics["gate_decision"]
        gate_cls = f"gate-{gate}"
        gate_labels = {
            "correct": "High confidence context",
            "ambiguous": "Moderate confidence context",
            "incorrect": "Insufficient context",
        }
        st.markdown(
            f'<div class="{gate_cls}">'
            f'<strong>Gate:</strong> {gate_labels.get(gate, gate)} &nbsp;|&nbsp; '
            f'Mean relevance: {metrics["gate_mean_score"]:.3f} &nbsp;|&nbsp; '
            f'Mode: {resp["generation_mode"]}'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.markdown("")
        st.markdown(resp["answer"])

        # Pipeline metrics
        st.markdown("#### Pipeline Metrics")
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("Retrieval", f"{metrics['retrieval_latency_ms']:.0f} ms")
        mc2.metric("Reranking", f"{metrics['rerank_latency_ms']:.0f} ms")
        mc3.metric("Generation", f"{metrics['generation_latency_ms']:.0f} ms")
        mc4.metric("Total", f"{metrics['total_latency_ms']:.0f} ms")

        rcol1, rcol2 = st.columns(2)
        rcol1.metric("Candidates retrieved", metrics["num_candidates_retrieved"])
        rcol2.metric("After reranking", metrics["num_candidates_reranked"])

        # Source citations
        if resp["sources"]:
            st.markdown("#### Retrieved Sources")
            for i, src in enumerate(resp["sources"], start=1):
                retriever_label = _retriever_badge(src["retriever"])
                score_bar = _score_bar(max(src["rerank_score"], 0))
                ranks = []
                if src.get("dense_rank"):
                    ranks.append(f"dense rank #{src['dense_rank']}")
                if src.get("sparse_rank"):
                    ranks.append(f"BM25 rank #{src['sparse_rank']}")
                rank_str = " | ".join(ranks)

                with st.expander(
                    f"[{i}] {src['source']} — {src['document_category']}",
                    expanded=(i == 1),
                ):
                    st.markdown(
                        f"**Retriever:** {retriever_label} &nbsp;|&nbsp; "
                        f"**Rerank score:** {src['rerank_score']:.4f} &nbsp;|&nbsp; "
                        f"{rank_str}",
                        unsafe_allow_html=True,
                    )
                    st.markdown(score_bar, unsafe_allow_html=True)
                    st.markdown("")
                    st.markdown(f"*{src['text'][:600]}{'...' if len(src['text']) > 600 else ''}*")

    # Chat history
    if len(st.session_state.chat_history) > 1:
        with st.expander("Query history", expanded=False):
            for entry in reversed(st.session_state.chat_history[:-1]):
                st.markdown(f"**Q:** {entry['question']}")
                st.markdown(f"**A:** {entry['answer'][:200]}...")
                st.divider()
