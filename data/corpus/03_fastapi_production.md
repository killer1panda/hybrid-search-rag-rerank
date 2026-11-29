---
title: FastAPI Production Service Patterns
category: backend
doc_id: fastapi-production
---

## Async Endpoints vs Threadpool Offloading
In FastAPI, declaring a route with `async def` executes it directly on the asyncio event loop. Calling CPU-bound PyTorch embedding inference or synchronous `psycopg` queries inside `async def` blocks the entire event loop for all concurrent clients. Either declare CPU-bound endpoints as standard `def` routes so Starlette dispatches them to AnyIO's worker threadpool, or explicitly await `run_in_threadpool(...)`.

## Multipart Upload Streaming Limits
When handling file ingestion via `UploadFile`, Starlette uses `SpooledTemporaryFile` with an in-memory threshold of 1 MiB (`1048576` bytes). Payloads below 1 MiB remain in RAM, while larger multipart uploads automatically spill to temporary disk storage to prevent out-of-memory crashes. Always stream large files in chunks with `await file.read(65536)` rather than calling `await file.read()` unbounded.

## Graceful Lifespan Model Warmup
Loading transformer weights lazily on the first HTTP request causes a multi-second cold-start timeout on Kubernetes readiness probes. Use FastAPI's `@asynccontextmanager` `lifespan` hook to pre-initialize the vector store connection pool and warm up both the bi-encoder and cross-encoder models before `/health` reports `200 OK`.

## Rate Limiting and HTTP 429 Backoff Policy
Public search endpoints should enforce token-bucket rate limits returning `HTTP 429 Too Many Requests` with a `Retry-After` header. Clients calling upstream LLM APIs on `/rag/answer` must implement exponential backoff with full jitter (`sleep = random.uniform(0, min(cap, base * 2 ** attempt))`) so synchronized retries do not amplify upstream saturation.
