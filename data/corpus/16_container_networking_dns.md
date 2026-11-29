---
title: Container Networking and DNS Caching on Linux
category: infrastructure
doc_id: container-networking-dns
---

## ndots:5 DNS Lookup Amplification in Kubernetes
Default Kubernetes `/etc/resolv.conf` injects `options ndots:5`, causing glibc to append up to four cluster search suffixes before resolving external FQDNs like `api.openai.com`. Mitigate this latency amplification by terminating external hostnames with a trailing dot or configuring `dnsConfig` with `ndots:2`.

## Connection Keep-Alive and Ephemeral Port Exhaustion
Creating a fresh TLS connection per HTTP request exhausts client ephemeral ports (`32768–60999`) and adds 3-RTT handshake latency. Reuse a shared `httpx.AsyncClient` or `requests.Session` pool bound to application lifespan so persistent HTTP/1.1 or HTTP/2 sockets remain open across requests.

## CoreDNS NodeLocal DNSCache Deployment
High-throughput RAG ingestion workers resolving thousands of webhook URLs can saturate cluster-wide CoreDNS pods and trigger `conntrack` UDP race conditions. Enable `NodeLocal DNSCache` as a DaemonSet listening on a link-local IP so DNS queries stay node-local over TCP fallback.
