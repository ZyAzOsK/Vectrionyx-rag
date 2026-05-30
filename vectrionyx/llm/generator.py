"""
LLM generation layer.

Supports two modes:
    1. Production: Calls Google Gemini (gemini-2.0-flash) via the google-genai SDK.
       Requires GEMINI_API_KEY in the environment / .env file.
    2. Mock: Returns a structured template response that echoes the retrieved context.
       Fully demonstrates the pipeline without needing an API key.

The generator receives the reranked context chunks, the gate result,
and the user query, then constructs a grounded prompt.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from google import genai
from google.genai import types

from config import settings
from vectrionyx.corrective.gate import GateResult

logger = logging.getLogger(__name__)


@dataclass
class GenerationResult:
    """Output from the LLM generation step."""

    answer: str
    sources_used: list[dict]    # Which chunks were cited in the prompt
    mode: str                   # "gemini" or "mock"
    prompt_tokens: int          # Estimated token count sent to LLM
    gate_decision: str


def _build_prompt(
    query: str,
    chunks: list[dict],
    gate_result: GateResult,
) -> str:
    """Construct the grounded RAG prompt.

    Each chunk is numbered and attributed to its source document so the
    LLM can cite specific sections in its answer.
    """
    context_lines = []
    for i, chunk in enumerate(chunks, start=1):
        source = chunk.get("metadata", {}).get("source", "unknown")
        category = chunk.get("metadata", {}).get("document_category", "")
        score = chunk.get("rerank_score", 0.0)
        context_lines.append(
            f"[{i}] Source: {source} | Category: {category} | Relevance: {score:.3f}\n"
            f"{chunk['text']}\n"
        )

    context_block = "\n---\n".join(context_lines)

    disclaimer_section = ""
    if gate_result.disclaimer:
        disclaimer_section = f"\nIMPORTANT CAVEAT: {gate_result.disclaimer}\n"

    return (
        "You are a precise document intelligence assistant. "
        "Answer the user's question using ONLY the provided document excerpts. "
        "Cite sources by their bracket numbers (e.g., [1], [2]). "
        "If the excerpts do not contain enough information, say so explicitly — do not guess.\n"
        f"{disclaimer_section}"
        f"\n=== DOCUMENT EXCERPTS ===\n{context_block}\n"
        f"=== USER QUESTION ===\n{query}\n"
        f"\n=== ANSWER ==="
    )


class LLMGenerator:
    """Generates answers using Google Gemini or a local mock."""

    def __init__(self) -> None:
        self._api_key = settings.gemini_api_key
        self._model_name = settings.gemini_model
        self._client = None

    def _get_client(self):
        """Lazily initialize the Gemini client."""
        if self._client is None:
            from google import genai  # type: ignore
            self._client = genai.Client(api_key=self._api_key)
        return self._client

    # ------------------------------------------------------------------ #
    # Public interface
    # ------------------------------------------------------------------ #

    def generate(
        self,
        query: str,
        reranked_chunks: list[dict],
        gate_result: GateResult,
    ) -> GenerationResult:
        """Generate an answer from the retrieved context.

        Args:
            query: The user's question.
            reranked_chunks: Top chunks from the reranker.
            gate_result: Output from the corrective gate.

        Returns:
            GenerationResult with the answer and generation metadata.
        """
        # Gate blocked the LLM call — return graceful fallback
        if not gate_result.should_proceed:
            return GenerationResult(
                answer=(
                    "The indexed documents do not contain relevant information to answer "
                    f"'{query}'. Please try rephrasing your question, or upload additional "
                    "documents that cover this topic."
                ),
                sources_used=[],
                mode="gated_fallback",
                prompt_tokens=0,
                gate_decision=gate_result.decision.value,
            )

        prompt = _build_prompt(query, reranked_chunks, gate_result)
        estimated_tokens = len(prompt.split())

        if self._api_key:
            return self._call_gemini(query, prompt, reranked_chunks, estimated_tokens, gate_result)
        else:
            logger.warning(
                "GEMINI_API_KEY not set — using mock LLM. "
                "Set the key in .env to enable Gemini."
            )
            return self._mock_response(query, reranked_chunks, estimated_tokens, gate_result)

    # ------------------------------------------------------------------ #
    # Gemini generation
    # ------------------------------------------------------------------ #

    def _call_gemini(
        self,
        query: str,
        prompt: str,
        chunks: list[dict],
        token_estimate: int,
        gate_result: GateResult,
    ) -> GenerationResult:
        """Call the Gemini API with the grounded prompt."""
        try:
            client = self._get_client()
            response = client.models.generate_content(
                model=self._model_name,
                contents=prompt,
            )
            answer = response.text.strip()
            logger.info(
                "Gemini response received (gate=%s, chunks=%d)",
                gate_result.decision.value,
                len(chunks),
            )
            return GenerationResult(
                answer=answer,
                sources_used=chunks,
                mode="gemini",
                prompt_tokens=token_estimate,
                gate_decision=gate_result.decision.value,
            )
        except Exception as exc:
            logger.error("Gemini API error: %s — falling back to mock", exc)
            return self._mock_response(
                query, chunks, token_estimate, gate_result
            )

    # ------------------------------------------------------------------ #
    # Mock response (no API key required)
    # ------------------------------------------------------------------ #

    def _mock_response(
        self,
        query: str,
        chunks: list[dict],
        token_estimate: int,
        gate_result: GateResult,
    ) -> GenerationResult:
        """Return a structured mock answer for development / demo without an API key."""
        chunk_summaries = []
        for i, chunk in enumerate(chunks[:3], start=1):
            source = chunk.get("metadata", {}).get("source", "unknown")
            preview = chunk["text"][:150].replace("\n", " ")
            chunk_summaries.append(f"  [{i}] From '{source}': {preview}...")

        context_preview = "\n".join(chunk_summaries)
        disclaimer = f"\n\n{gate_result.disclaimer}" if gate_result.disclaimer else ""

        answer = (
            f"[MOCK RESPONSE — set GEMINI_API_KEY in .env for real answers]\n\n"
            f"Based on the retrieved document context, here is a synthesized answer "
            f"to '{query}':\n\n"
            f"The following {len(chunks)} relevant passage(s) were found:\n"
            f"{context_preview}\n\n"
            f"Gate decision: {gate_result.decision.value} "
            f"(mean relevance: {gate_result.mean_relevance_score:.3f})"
            f"{disclaimer}"
        )

        return GenerationResult(
            answer=answer,
            sources_used=chunks,
            mode="mock",
            prompt_tokens=token_estimate,
            gate_decision=gate_result.decision.value,
        )


_generator: LLMGenerator | None = None


def get_generator() -> LLMGenerator:
    global _generator
    if _generator is None:
        _generator = LLMGenerator()
    return _generator
