"""In-memory query LRU/TTL cache, query audit history, and Prometheus metrics registry."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict, deque
from datetime import UTC, datetime
from typing import Any


class QueryLRUCache:
    """Thread-safe bounded LRU cache with per-entry TTL."""

    def __init__(self, max_entries: int = 256, ttl_seconds: int = 120) -> None:
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self._lock = threading.Lock()
        self._store: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def make_key(namespace: str, payload: dict[str, Any]) -> str:
        raw = json.dumps({"ns": namespace, "payload": payload}, sort_keys=True, default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, key: str) -> Any | None:
        if self.ttl_seconds <= 0:
            return None
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self.misses += 1
                return None
            expires_at, value = entry
            if now >= expires_at:
                del self._store[key]
                self.misses += 1
                return None
            self._store.move_to_end(key)
            self.hits += 1
            return value

    def set(self, key: str, value: Any) -> None:
        if self.ttl_seconds <= 0:
            return
        expires_at = time.monotonic() + self.ttl_seconds
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = (expires_at, value)
            while len(self._store) > self.max_entries:
                self._store.popitem(last=False)

    def invalidate(self) -> None:
        with self._lock:
            self._store.clear()

    @property
    def hit_rate(self) -> float:
        with self._lock:
            total = self.hits + self.misses
            return round(self.hits / total, 4) if total > 0 else 0.0

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total = self.hits + self.misses
            return {
                "entries": len(self._store),
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": round(self.hits / total, 4) if total > 0 else 0.0,
            }


class QueryHistoryBuffer:
    """Thread-safe ring buffer recording recent retrieval queries."""

    def __init__(self, max_items: int = 50) -> None:
        self._lock = threading.Lock()
        self._items: deque[dict[str, Any]] = deque(maxlen=max_items)

    def record(
        self,
        endpoint: str,
        query: str,
        mode: str,
        top_chunk_id: str | None,
        total_ms: float,
        cache_hit: bool,
    ) -> None:
        with self._lock:
            self._items.appendleft(
                {
                    "timestamp_utc": datetime.now(UTC).isoformat(),
                    "endpoint": endpoint,
                    "query": query,
                    "mode": mode,
                    "top_chunk_id": top_chunk_id,
                    "total_ms": total_ms,
                    "cache_hit": cache_hit,
                }
            )

    def list_items(self, limit: int = 25) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._items)[:limit]

    def clear(self) -> None:
        with self._lock:
            self._items.clear()


class MetricsRegistry:
    """Lightweight thread-safe Prometheus exposition metrics registry."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._started_at = time.monotonic()
        self._http_requests: dict[tuple[str, str, int], int] = {}
        self._http_latency_sum_ms: dict[str, float] = {}
        self._retrieval_calls: dict[str, int] = {}

    @property
    def uptime_seconds(self) -> float:
        return round(time.monotonic() - self._started_at, 2)

    def observe_http(self, method: str, path: str, status_code: int, duration_ms: float) -> None:
        with self._lock:
            key = (method, path, status_code)
            self._http_requests[key] = self._http_requests.get(key, 0) + 1
            self._http_latency_sum_ms[path] = self._http_latency_sum_ms.get(path, 0.0) + duration_ms

    def observe_retrieval(self, mode: str) -> None:
        with self._lock:
            self._retrieval_calls[mode] = self._retrieval_calls.get(mode, 0) + 1

    def snapshot(self, index_stats: dict[str, Any], cache_stats: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            return {
                "uptime_seconds": self.uptime_seconds,
                "total_http_requests": sum(self._http_requests.values()),
                "retrieval_calls_by_mode": dict(self._retrieval_calls),
                "cache": cache_stats,
                "index": index_stats,
            }

    def prometheus_text(self, index_stats: dict[str, Any], cache_stats: dict[str, Any]) -> str:
        lines = [
            "# HELP rag_uptime_seconds Process uptime in seconds",
            "# TYPE rag_uptime_seconds gauge",
            f"rag_uptime_seconds {self.uptime_seconds}",
            "# HELP rag_indexed_chunks Number of chunks in sparse BM25 index",
            "# TYPE rag_indexed_chunks gauge",
            f"rag_indexed_chunks {index_stats.get('indexed_chunks', 0)}",
            "# HELP rag_indexed_documents Number of unique indexed documents",
            "# TYPE rag_indexed_documents gauge",
            f"rag_indexed_documents {index_stats.get('indexed_documents', 0)}",
            "# HELP rag_cache_hit_rate Query cache hit ratio",
            "# TYPE rag_cache_hit_rate gauge",
            f"rag_cache_hit_rate {cache_stats.get('hit_rate', 0.0)}",
            "# HELP rag_http_requests_total Total HTTP requests by method, path, and status",
            "# TYPE rag_http_requests_total counter",
        ]
        with self._lock:
            for (method, path, status), count in sorted(self._http_requests.items()):
                lines.append(
                    f'rag_http_requests_total{{method="{method}",path="{path}",status="{status}"}} {count}'
                )
            lines.extend(
                [
                    "# HELP rag_retrieval_requests_total Retrieval requests by mode",
                    "# TYPE rag_retrieval_requests_total counter",
                ]
            )
            for mode, count in sorted(self._retrieval_calls.items()):
                lines.append(f'rag_retrieval_requests_total{{mode="{mode}"}} {count}')
        return "\n".join(lines) + "\n"
