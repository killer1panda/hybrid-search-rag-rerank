---
title: OAuth2, OIDC, and API Token Security Standard
category: security
doc_id: auth-security
---

## Short-Lived Access Tokens and Refresh Rotation
Issue stateless JWT access tokens with a maximum lifetime of 15 minutes (`exp` claim) and pair them with opaque refresh tokens stored as SHA-256 hashes in PostgreSQL. Enforce single-use refresh token rotation: if a previously rotated refresh token is replayed, immediately revoke the entire token family to contain theft.

## PKCE for Public SPA and Mobile Clients
Public clients cannot safely store a `client_secret`. Always require Authorization Code Flow with Proof Key for Code Exchange (`PKCE`) using `code_challenge_method=S256`. The legacy Implicit Flow (`response_type=token`) is strictly deprecated because access tokens leak via browser history and `Referer` headers.

## Preventing SSRF in Webhook and URL Ingestion
When a RAG ingestion endpoint accepts remote URLs to fetch Markdown or HTML documents, attackers can supply internal metadata addresses such as `http://169.254.169.254/latest/meta-data/`. Resolve the hostname before connecting, reject loopback, link-local, and RFC 1918 private IP ranges, and disable automatic HTTP redirects or re-validate every redirect target.

## Webhook Signature Verification with HMAC
Incoming ingestion webhooks must verify the `X-Signature-256` header by computing an HMAC-SHA256 digest over the raw request body bytes using a shared secret. Compare digests with `hmac.compare_digest` in constant time and reject timestamps older than 300 seconds (`X-Request-Timestamp`) to prevent replay attacks.
