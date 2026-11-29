---
title: Incident Postmortem — Search Recall Regression INC-2041
category: incidents
doc_id: incident-inc-2041
---

## Incident Summary INC-2041
On October 14, customer search Recall@5 dropped from 0.91 to 0.62 for 47 minutes following deployment `v2.18.0`. Users searching for exact error symbols (`ERR_JWT_CLOCK_SKEW`, `sysctl net.ipv4.tcp_tw_reuse`) received generic authentication overview articles instead of specific troubleshooting runbooks.

## Root Cause Analysis
Deployment `v2.18.0` refactored the BM25 tokenizer to strip all punctuation and split purely on whitespace after lowercasing, while simultaneously accidentally setting `bm25_weight = 0.0` in the Helm configmap. With sparse lexical matching disabled, dense embeddings alone could not distinguish exact symbol names from broad conceptual guides.

## Mitigation and Corrective Actions
Restoring `bm25_weight = 0.45`, re-enabling sub-token-preserving identifier tokenization, and gating deployments on the automated `Recall@5 >= 0.85` and `MRR@10 >= 0.80` benchmark CI check resolved the regression. A regression test for `INC-2041` exact-code queries was added to `golden_queries.json`.

## Linux Kernel Tuning Reference tcp_tw_reuse
For high-throughput reverse proxies exhausting ephemeral ports in `TIME_WAIT` state, enable `sysctl -w net.ipv4.tcp_tw_reuse=1` on outbound-heavy client nodes (requires `tcp_timestamps=1`). Note that `tcp_tw_recycle` was removed in Linux 4.12 because it broke NAT clients behind shared gateways.
