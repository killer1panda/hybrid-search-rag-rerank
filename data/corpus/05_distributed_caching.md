---
title: Distributed Caching and Thundering Herd Mitigation
category: architecture
doc_id: distributed-caching
---

## Cache-Aside vs Write-Through Patterns
In cache-aside, the application checks Redis first, queries PostgreSQL on a miss, and populates Redis with a TTL. Write-through updates the cache synchronously alongside the database write, eliminating stale reads at the cost of higher write latency and caching cold keys that may never be read again.

## Request Coalescing and Singleflight
When a popular cached key expires, hundreds of concurrent workers experience a cache miss simultaneously and stampede the origin database—a failure mode known as the thundering herd problem. Mitigate this with singleflight request coalescing: in-process or distributed locks ensure only one leader fetches the value from the origin while concurrent callers await the same future.

## Probabilistic Early Expiration (XFetch)
Even without distributed locks, probabilistic early expiration (the XFetch algorithm) prevents synchronized expiry stampedes. Before a key's TTL actually reaches zero, workers recompute the cache entry early with probability proportional to `delta * beta * ln(rand())`, spreading refresh work smoothly before expiration.

## Preventing Cache Penetration with Bloom Filters
If malicious traffic requests non-existent document IDs repeatedly, cache-aside forwards every lookup to the database because negative misses are not cached. Counteract cache penetration by caching short-TTL sentinel `NULL` markers (e.g., 30 seconds) or placing an in-memory Bloom filter in front of the storage layer.
