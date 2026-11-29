"""Grounded RAG answer synthesis with OpenAI-compatible LLM or extractive fallback."""

from __future__ import annotations

import logging
import re

import httpx

from rag.bm25_index import tokenize
from rag.models import Citation, ScoredChunk

logger = logging.getLogger(__name__)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def build_citations(chunks: list[ScoredChunk]) -> list[Citation]:
    """Build ordered Citation metadata from retrieved chunks."""
    return [
        Citation(
            citation_index=idx,
            chunk_id=c.chunk_id,
            doc_id=c.doc_id,
            title=c.title,
            section=c.section,
            score=c.score,
        )
        for idx, c in enumerate(chunks, start=1)
    ]


class GroundedAnswerGenerator:
    """Generates citation-grounded answers using an LLM if configured, else extractive synthesis."""

    def __init__(
        self,
        api_key: str = "",
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini",
    ) -> None:
        self.api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")
        self.model = model

    def generate(self, query: str, chunks: list[ScoredChunk]) -> tuple[str, str]:
        """Return (answer_text, generator_backend_label)."""
        if not chunks:
            return (
                "No relevant passages were found in the indexed knowledge base for this query.",
                "extractive-fallback",
            )

        if self.api_key:
            try:
                answer = self._call_openai_compatible(query, chunks)
                return answer, f"openai:{self.model}"
            except (httpx.HTTPError, KeyError, ValueError) as exc:
                logger.warning("LLM generation failed (%s); falling back to extractive answer.", exc)

        return self._extractive_answer(query, chunks), "extractive-local"

    def _call_openai_compatible(self, query: str, chunks: list[ScoredChunk]) -> str:
        context_blocks = []
        for idx, c in enumerate(chunks, start=1):
            header = f"[{idx}] {c.title}" + (f" ({c.section})" if c.section else "")
            context_blocks.append(f"{header}\n{c.content}")

        system_prompt = (
            "You are a precise technical assistant. Answer the user's question using ONLY "
            "the provided context passages. Cite supporting passages inline as [1], [2], etc. "
            "If the context does not contain enough information, state what is missing."
        )
        user_prompt = f"Question: {query}\n\nContext:\n" + "\n\n".join(context_blocks)

        resp = httpx.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "temperature": 0.1,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=25.0,
        )
        resp.raise_for_status()
        data = resp.json()
        return str(data["choices"][0]["message"]["content"]).strip()

    def _extractive_answer(self, query: str, chunks: list[ScoredChunk]) -> str:
        q_tokens = set(tokenize(query))
        selected_lines: list[str] = []

        for idx, chunk in enumerate(chunks[:3], start=1):
            sentences = [
                s.strip(" -*\t")
                for s in _SENTENCE_SPLIT_RE.split(chunk.content)
                if len(s.strip()) >= 20
            ]
            if not sentences:
                snippet = chunk.content.strip().replace("\n", " ")[:220]
                selected_lines.append(f"{snippet} [{idx}]")
                continue

            best_sentence = max(
                sentences,
                key=lambda s: (
                    len(q_tokens & set(tokenize(s))) / max(1, len(q_tokens)),
                    -len(s) / 1000.0,
                ),
            )
            selected_lines.append(f"{best_sentence} [{idx}]")

        return " ".join(selected_lines)
