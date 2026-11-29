---
title: Redis Deployment Topology and Failover Runbook
category: architecture
doc_id: redis-topology-failover
---

## Redis Sentinel vs Redis Cluster
Use Redis Sentinel for high availability when your working dataset fits comfortably inside a single primary's RAM (< 32 GB) and you rely on multi-key Lua transactions without shard constraints. Choose Redis Cluster when horizontal write sharding across multiple primaries is mandatory.

## Connection Storms After Redis Failover
When a Redis Sentinel failover promotes a replica, existing FastAPI pods holding stale TCP sockets hang until OS TCP keepalive expires. Configure socket timeouts (`socket_timeout=0.5`, `socket_connect_timeout=0.5`) and `health_check_interval=15` in the Redis client to drop dead connections immediately.

## Cold Cache Warmup Strategy
Restarting an empty Redis cluster shifts 100% of read traffic onto PostgreSQL simultaneously. Before shifting production DNS to a fresh cache cluster, run a background warmup job replaying the top 10,000 queries from the previous 24-hour access log at a throttled rate.
