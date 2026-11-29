"""Unit tests for SSRF validation, rate limiting, PII redaction, cache, and metrics."""

import time

import pytest

from rag.api.cache import MetricsRegistry, QueryHistoryBuffer, QueryLRUCache
from rag.api.security import SlidingWindowRateLimiter, redact_pii, validate_safe_url


@pytest.mark.parametrize(
    "bad_url",
    [
        "file:///etc/passwd",
        "ftp://example.com/file.md",
        "http://169.254.169.254/latest/meta-data/",
        "http://127.0.0.1:8000/health",
        "http://localhost:5432/",
        "http://10.0.0.5/internal",
        "http://192.168.1.1/admin",
    ],
)
def test_validate_safe_url_blocks_ssrf_targets(bad_url: str) -> None:
    with pytest.raises(ValueError):
        validate_safe_url(bad_url)


def test_redact_pii_scrubs_emails_and_tokens() -> None:
    raw = "user=alice@example.com auth=Bearer secret.jwt.token key=sk-abcdefgh12345"
    scrubbed = redact_pii(raw)
    assert "alice@example.com" not in scrubbed
    assert "secret.jwt.token" not in scrubbed
    assert "sk-abcdefgh12345" not in scrubbed
    assert "[REDACTED_EMAIL]" in scrubbed
    assert "[REDACTED_TOKEN]" in scrubbed
    assert "[REDACTED_KEY]" in scrubbed


def test_rate_limiter_enforces_rpm_cap() -> None:
    limiter = SlidingWindowRateLimiter(requests_per_minute=2)
    assert limiter.check("1.2.3.4")[0] is True
    assert limiter.check("1.2.3.4")[0] is True
    allowed, retry_after = limiter.check("1.2.3.4")
    assert allowed is False
    assert retry_after >= 1


def test_query_lru_cache_eviction_ttl_and_invalidation() -> None:
    cache = QueryLRUCache(max_entries=2, ttl_seconds=10)
    k1 = cache.make_key("search", {"q": "a"})
    k2 = cache.make_key("search", {"q": "b"})
    k3 = cache.make_key("search", {"q": "c"})

    cache.set(k1, "v1")
    cache.set(k2, "v2")
    assert cache.get(k1) == "v1"  # promotes k1, k2 is now LRU
    cache.set(k3, "v3")  # evicts k2
    assert cache.get(k2) is None
    assert cache.get(k1) == "v1"
    assert cache.get(k3) == "v3"
    assert cache.hit_rate > 0.0

    cache.invalidate()
    assert cache.get(k1) is None


def test_query_lru_cache_ttl_expiration() -> None:
    cache = QueryLRUCache(max_entries=10, ttl_seconds=1)
    k = cache.make_key("search", {"q": "ttl"})
    cache.set(k, "val")
    time.sleep(1.05)
    assert cache.get(k) is None


def test_history_buffer_and_metrics_prometheus() -> None:
    history = QueryHistoryBuffer(max_items=2)
    history.record("/search", "q1", "hybrid", "c1", 10.0, False)
    history.record("/search", "q2", "bm25", "c2", 1.2, True)
    history.record("/compare", "q3", "rrf", "c3", 15.0, False)
    items = history.list_items()
    assert len(items) == 2
    assert items[0]["query"] == "q3"

    metrics = MetricsRegistry()
    metrics.observe_http("POST", "/search", 200, 12.5)
    metrics.observe_retrieval("hybrid_rerank")
    text = metrics.prometheus_text({"indexed_chunks": 85, "indexed_documents": 24}, {"hit_rate": 0.5})
    assert "rag_indexed_chunks 85" in text
    assert 'rag_retrieval_requests_total{mode="hybrid_rerank"} 1' in text
