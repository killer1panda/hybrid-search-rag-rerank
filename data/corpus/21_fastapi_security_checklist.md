---
title: FastAPI Security Hardening and CORS Checklist
category: security
doc_id: fastapi-security-checklist
---

## CORS Origin Allowlisting with Credentials
Never combine `allow_origins=["*"]` with `allow_credentials=True` in FastAPI's `CORSMiddleware`. Browsers reject wildcard credentialed responses, and reflecting arbitrary `Origin` headers exposes authenticated endpoints to cross-origin data theft. Explicitly enumerate trusted frontend origins per environment.

## Request Size Limits and Slowloris Protection
FastAPI itself does not enforce a global HTTP body cap prior to parsing JSON payloads. Place Nginx or Envoy in front of Uvicorn with `client_max_body_size 10m` and strict header/body read timeouts (`limit_concurrency` and `--timeout-keep-alive 5`) to prevent slow-body memory exhaustion.

## Validating JWT Clock Skew and Audience Claims
Distributed API pods experience minor NTP drift, causing valid tokens issued milliseconds earlier to fail `nbf` or `iat` checks with `ERR_JWT_CLOCK_SKEW`. Allow a bounded 30-second `leeway` in JWT verification while strictly enforcing `aud`, `iss`, and `alg` (never accepting `alg=none`).
