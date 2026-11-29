"""Persistent BM25 sparse lexical retriever with technical-token awareness."""

from __future__ import annotations

import math
import pickle
import re
import threading
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from rag.models import DocumentChunk


class _SmoothedBM25Okapi(BM25Okapi):
    """BM25Okapi with Lucene-style strictly positive IDF smoothing for small/skewed corpora."""

    def _calc_idf(self, nd: dict[str, int]) -> None:
        for word, freq in nd.items():
            self.idf[word] = math.log(1.0 + (self.corpus_size - freq + 0.5) / (freq + 0.5))

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "he",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "that",
        "the",
        "to",
        "was",
        "were",
        "will",
        "with",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "how",
        "do",
        "does",
        "did",
        "can",
        "should",
        "would",
        "could",
    }
)

_RAW_TOKEN_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._:/-]*[a-zA-Z0-9]|[a-zA-Z0-9]+")
_SUB_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Tokenize text preserving technical identifiers AND expanding sub-tokens.

    For example, 'hnsw.ef_search' emits ['hnsw.ef_search', 'hnsw', 'ef', 'search']
    so exact config flags get strong IDF boosts while partial matches still work.
    """
    tokens: list[str] = []
    for raw in _RAW_TOKEN_RE.findall(text.lower()):
        cleaned = raw.strip("._:/-")
        if not cleaned or cleaned in _STOPWORDS:
            continue
        tokens.append(cleaned)
        if any(sep in cleaned for sep in (".", "_", "-", "/", ":")):
            for sub in _SUB_TOKEN_RE.findall(cleaned):
                if sub and sub not in _STOPWORDS and sub != cleaned:
                    tokens.append(sub)
    return tokens


def _matches_filters(metadata: dict[str, Any], filters: dict[str, Any] | None) -> bool:
    if not filters:
        return True
    for key, expected in filters.items():
        if metadata.get(key) != expected:
            return False
    return True


class BM25Index:
    """Thread-safe persistent BM25Okapi index over DocumentChunk objects."""

    def __init__(self, persist_path: Path | None = None) -> None:
        self.persist_path = persist_path
        self._lock = threading.RLock()
        self._chunks: list[DocumentChunk] = []
        self._chunk_by_id: dict[str, int] = {}
        self._tokenized_corpus: list[list[str]] = []
        self._bm25: BM25Okapi | None = None
        if persist_path and persist_path.exists():
            self.load()

    def __len__(self) -> int:
        return len(self._chunks)

    @property
    def document_count(self) -> int:
        return len({c.doc_id for c in self._chunks})

    def _rebuild(self) -> None:
        self._chunk_by_id = {c.chunk_id: i for i, c in enumerate(self._chunks)}
        self._tokenized_corpus = [
            tokenize(f"{c.title} {c.section} {c.content}") for c in self._chunks
        ]
        self._bm25 = _SmoothedBM25Okapi(self._tokenized_corpus) if self._tokenized_corpus else None

    def upsert(self, chunks: list[DocumentChunk]) -> None:
        """Insert or update chunks in the BM25 index."""
        if not chunks:
            return
        with self._lock:
            incoming_ids = {c.chunk_id for c in chunks}
            remaining = [c for c in self._chunks if c.chunk_id not in incoming_ids]
            self._chunks = remaining + chunks
            self._rebuild()
            self.save()

    def delete_by_doc_ids(self, doc_ids: list[str]) -> int:
        """Delete all chunks belonging to the given doc_ids."""
        if not doc_ids:
            return 0
        target = set(doc_ids)
        with self._lock:
            before = len(self._chunks)
            self._chunks = [c for c in self._chunks if c.doc_id not in target]
            removed = before - len(self._chunks)
            if removed > 0:
                self._rebuild()
                self.save()
            return removed

    def clear(self) -> None:
        """Reset the index completely."""
        with self._lock:
            self._chunks = []
            self._chunk_by_id = {}
            self._tokenized_corpus = []
            self._bm25 = None
            if self.persist_path and self.persist_path.exists():
                self.persist_path.unlink()

    def list_documents(self) -> list[dict[str, Any]]:
        """Summarize indexed documents with chunk counts."""
        with self._lock:
            summary: dict[str, dict[str, Any]] = {}
            for c in self._chunks:
                entry = summary.setdefault(
                    c.doc_id,
                    {
                        "doc_id": c.doc_id,
                        "title": c.title,
                        "category": c.metadata.get("category", "general"),
                        "source": c.metadata.get("source", "manual"),
                        "chunk_count": 0,
                    },
                )
                entry["chunk_count"] += 1
            return list(summary.values())

    def get_document_chunks(self, doc_id: str) -> list[DocumentChunk]:
        """Return all indexed chunks for a document ordered by chunk_index."""
        with self._lock:
            matching = [c for c in self._chunks if c.doc_id == doc_id]
            matching.sort(key=lambda c: c.chunk_index)
            return matching

    def search(
        self,
        query: str,
        top_k: int = 25,
        filters: dict[str, Any] | None = None,
    ) -> list[tuple[DocumentChunk, float]]:
        """Return top_k (DocumentChunk, bm25_score) pairs matching query and filters."""
        with self._lock:
            if not self._bm25 or not self._chunks:
                return []
            q_tokens = tokenize(query)
            if not q_tokens:
                return []
            scores = self._bm25.get_scores(q_tokens)
            ranked_indices = sorted(
                range(len(scores)),
                key=lambda idx: float(scores[idx]),
                reverse=True,
            )
            results: list[tuple[DocumentChunk, float]] = []
            for idx in ranked_indices:
                score = float(scores[idx])
                if score <= 0.0:
                    continue
                chunk = self._chunks[idx]
                if not _matches_filters(chunk.metadata, filters):
                    continue
                results.append((chunk, score))
                if len(results) >= top_k:
                    break
            return results

    def save(self) -> None:
        """Persist chunks to disk if persist_path is configured."""
        if not self.persist_path:
            return
        self.persist_path.parent.mkdir(parents=True, exist_ok=True)
        payload = [c.model_dump() for c in self._chunks]
        with self.persist_path.open("wb") as fh:
            pickle.dump(payload, fh)

    def load(self) -> None:
        """Load chunks from disk and rebuild BM25 tables."""
        if not self.persist_path or not self.persist_path.exists():
            return
        with self._lock:
            with self.persist_path.open("rb") as fh:
                payload = pickle.load(fh)
            self._chunks = [DocumentChunk.model_validate(item) for item in payload]
            self._rebuild()
