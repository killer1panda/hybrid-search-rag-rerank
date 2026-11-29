"""Persistent BM25 sparse lexical retriever with technical-token awareness."""

from __future__ import annotations

import math
import os
import pickle
import re
import tempfile
import threading
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from rag.models import DocumentChunk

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
_QUOTED_PHRASE_RE = re.compile(r'"([^"]{2,80})"')


class _SmoothedBM25Okapi(BM25Okapi):
    """BM25Okapi with Lucene-style strictly positive IDF smoothing for small/skewed corpora."""

    def _calc_idf(self, nd: dict[str, int]) -> None:
        for word, freq in nd.items():
            self.idf[word] = math.log(1.0 + (self.corpus_size - freq + 0.5) / (freq + 0.5))


def tokenize(text: str) -> list[str]:
    """Tokenize text preserving technical identifiers AND expanding sub-tokens."""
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


def matches_filters(metadata: dict[str, Any], filters: dict[str, Any] | None) -> bool:
    """Evaluate exact, case-insensitive string, or list-membership metadata filters."""
    if not filters:
        return True
    for key, expected in filters.items():
        actual = metadata.get(key)
        if isinstance(expected, (list, tuple, set)):
            expected_norm = {str(v).lower() for v in expected}
            if actual is None or str(actual).lower() not in expected_norm:
                return False
        elif isinstance(expected, str) and isinstance(actual, str):
            if actual.lower() != expected.lower():
                return False
        elif actual != expected:
            return False
    return True


class BM25Index:
    """Thread-safe persistent BM25Okapi index over DocumentChunk objects."""

    def __init__(
        self,
        persist_path: Path | None = None,
        k1: float = 1.5,
        b: float = 0.75,
        title_boost: int = 2,
        section_boost: int = 2,
    ) -> None:
        self.persist_path = persist_path
        self.k1 = k1
        self.b = b
        self.title_boost = title_boost
        self.section_boost = section_boost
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

    def _chunk_tokens(self, chunk: DocumentChunk) -> list[str]:
        tokens = tokenize(chunk.title) * self.title_boost
        if chunk.section:
            tokens.extend(tokenize(chunk.section) * self.section_boost)
        tokens.extend(tokenize(chunk.content))
        return tokens

    def _rebuild(self) -> None:
        self._chunk_by_id = {c.chunk_id: i for i, c in enumerate(self._chunks)}
        self._tokenized_corpus = [self._chunk_tokens(c) for c in self._chunks]
        self._bm25 = (
            _SmoothedBM25Okapi(self._tokenized_corpus, k1=self.k1, b=self.b)
            if self._tokenized_corpus
            else None
        )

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

    def get_doc_hashes(self) -> dict[str, str]:
        """Return mapping of doc_id -> stored content_sha256."""
        with self._lock:
            hashes: dict[str, str] = {}
            for c in self._chunks:
                if c.doc_id not in hashes:
                    h = c.metadata.get("content_sha256")
                    if isinstance(h, str):
                        hashes[c.doc_id] = h
            return hashes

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

    def get_neighbor_chunks(
        self,
        doc_id: str,
        chunk_index: int,
        window: int = 1,
    ) -> list[DocumentChunk]:
        """Return adjacent chunks from the same document within +/- window."""
        with self._lock:
            neighbors = [
                c
                for c in self._chunks
                if c.doc_id == doc_id
                and abs(c.chunk_index - chunk_index) <= window
                and c.chunk_index != chunk_index
            ]
            neighbors.sort(key=lambda c: c.chunk_index)
            return neighbors

    def get_categories(self) -> dict[str, int]:
        """Return document counts grouped by category."""
        with self._lock:
            seen_docs: dict[str, str] = {}
            for c in self._chunks:
                if c.doc_id not in seen_docs:
                    seen_docs[c.doc_id] = str(c.metadata.get("category", "general"))
            counts: dict[str, int] = {}
            for cat in seen_docs.values():
                counts[cat] = counts.get(cat, 0) + 1
            return dict(sorted(counts.items()))

    def get_stats(self) -> dict[str, Any]:
        """Return sparse corpus diagnostics (vocab size, avg length, total tokens)."""
        with self._lock:
            vocab = len(self._bm25.idf) if self._bm25 else 0
            total_tokens = sum(len(doc) for doc in self._tokenized_corpus)
            avg_len = round(total_tokens / len(self._tokenized_corpus), 1) if self._chunks else 0.0
            return {
                "vocab_size": vocab,
                "total_tokens": total_tokens,
                "avg_chunk_tokens": avg_len,
            }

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

            quoted_phrases = [p.lower() for p in _QUOTED_PHRASE_RE.findall(query)]
            raw_scores = self._bm25.get_scores(q_tokens)
            boosted_scores: list[tuple[int, float]] = []
            for idx, base in enumerate(raw_scores):
                score = float(base)
                if score <= 0.0:
                    continue
                chunk = self._chunks[idx]
                if not matches_filters(chunk.metadata, filters):
                    continue
                if quoted_phrases:
                    haystack = f"{chunk.title} {chunk.section} {chunk.content}".lower()
                    phrase_hits = sum(1 for phrase in quoted_phrases if phrase in haystack)
                    if phrase_hits > 0:
                        score *= 1.0 + 0.35 * phrase_hits
                boosted_scores.append((idx, score))

            boosted_scores.sort(key=lambda item: (-item[1], self._chunks[item[0]].chunk_id))
            return [(self._chunks[idx], score) for idx, score in boosted_scores[:top_k]]

    def save(self) -> None:
        """Persist chunks atomically to disk if persist_path is configured."""
        if not self.persist_path:
            return
        self.persist_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 2, "chunks": [c.model_dump() for c in self._chunks]}
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self.persist_path.parent),
            prefix=".bm25_",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "wb") as fh:
                pickle.dump(payload, fh)
            os.replace(tmp_name, self.persist_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def load(self) -> None:
        """Load chunks from disk (supporting v1 list or v2 dict payloads) and rebuild BM25."""
        if not self.persist_path or not self.persist_path.exists():
            return
        with self._lock:
            with self.persist_path.open("rb") as fh:
                payload = pickle.load(fh)
            raw_chunks = payload["chunks"] if isinstance(payload, dict) else payload
            self._chunks = [DocumentChunk.model_validate(item) for item in raw_chunks]
            self._rebuild()
