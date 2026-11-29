"""Security utilities: SSRF URL guard, rate limiting, optional API auth, and PII redaction."""

from __future__ import annotations

import hmac
import ipaddress
import re
import socket
import threading
import time
from collections import deque
from urllib.parse import urlparse

from fastapi import HTTPException, Request

_EMAIL_RE = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._-]+", re.IGNORECASE)
_APIKEY_RE = re.compile(r"(sk-[A-Za-z0-9]{8,})")


def redact_pii(text: str) -> str:
    """Scrub emails, Bearer tokens, and API key patterns from log strings."""
    cleaned = _EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    cleaned = _BEARER_RE.sub(r"\1[REDACTED_TOKEN]", cleaned)
    cleaned = _APIKEY_RE.sub("[REDACTED_KEY]", cleaned)
    return cleaned


def _is_disallowed_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def validate_safe_url(url: str) -> str:
    """Validate that a URL is public HTTP/HTTPS and does not target internal/metadata IPs."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https"):
        raise ValueError("Only http:// and https:// URLs are permitted.")
    host = parsed.hostname
    if not host:
        raise ValueError("URL must include a valid hostname.")
    if host.lower() in {"localhost", "localhost.localdomain"}:
        raise ValueError("Access to localhost is blocked by SSRF policy.")

    try:
        ip_literal = ipaddress.ip_address(host)
        if _is_disallowed_ip(ip_literal):
            raise ValueError(f"Access to restricted IP {ip_literal} is blocked by SSRF policy.")
        return url.strip()
    except ValueError as exc:
        if "SSRF policy" in str(exc):
            raise

    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
    except socket.gaierror as exc:
        raise ValueError(f"Unable to resolve hostname '{host}': {exc}") from exc

    for info in infos:
        addr = info[4][0]
        ip_obj = ipaddress.ip_address(addr.split("%")[0])
        if _is_disallowed_ip(ip_obj):
            raise ValueError(
                f"Hostname '{host}' resolves to restricted IP {ip_obj} (blocked by SSRF policy)."
            )

    return url.strip()


class SlidingWindowRateLimiter:
    """Thread-safe in-memory per-client sliding-window rate limiter."""

    def __init__(self, requests_per_minute: int = 120) -> None:
        self.rpm = requests_per_minute
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = {}

    def check(self, client_key: str) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds)."""
        if self.rpm <= 0:
            return True, 0
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            bucket = self._hits.setdefault(client_key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.rpm:
                retry_after = max(1, int(60.0 - (now - bucket[0])) + 1)
                return False, retry_after
            bucket.append(now)
            return True, 0


def verify_api_token(request: Request) -> None:
    """Enforce Bearer / X-API-Key token on mutating endpoints when configured."""
    expected = getattr(request.app.state.pipeline.settings, "api_auth_token", "").strip()
    if not expected:
        return

    auth_header = request.headers.get("Authorization", "")
    api_key_header = request.headers.get("X-API-Key", "")
    candidate = ""
    if auth_header.lower().startswith("bearer "):
        candidate = auth_header[7:].strip()
    elif api_key_header:
        candidate = api_key_header.strip()

    if not candidate or not hmac.compare_digest(candidate, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing API authentication token.")
