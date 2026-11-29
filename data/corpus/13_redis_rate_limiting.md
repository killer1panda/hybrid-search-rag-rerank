---
title: Redis Rate Limiting and Eviction Policies
category: architecture
doc_id: redis-rate-limiting
---

## Sliding Window vs Token Bucket in Redis
A fixed-window Redis `INCR` counter permits double the intended traffic burst across minute boundaries. Use a Lua-scripted sliding window log or token bucket (`HMGET` tokens and timestamp, refill atomically, `DECR`) to enforce smooth request quotas across distributed API gateways.

## Memory Eviction Policies allkeys-lru vs volatile-lru
Set `maxmemory-policy volatile-lru` when Redis simultaneously holds durable session keys (without TTL) and ephemeral cache entries (with TTL). Using `allkeys-lru` risks silently evicting persistent rate-limit state or refresh tokens under memory pressure.

## Redis Cluster Hash Tags for Multi-Key Lua Scripts
In Redis Cluster, multi-key Lua scripts fail with `CROSSSLOT Keys in request don't hash to the same slot` unless all keys share the same hash tag. Wrap the tenant or user identifier in curly braces—such as `ratelimit:{tenant_42}:tokens` and `ratelimit:{tenant_42}:ts`—to co-locate them on one shard.
