---
title: Kubernetes Scheduling and Pod Disruption Runbook
category: infrastructure
doc_id: kubernetes-runbook
---

## Readiness vs Liveness Probes for ML Services
A liveness probe restarts a container when it becomes deadlocked, whereas a readiness probe removes the pod from Service endpoints without killing it. Never point a liveness probe at an uncached model warmup check or a downstream database ping; transient DB blips would trigger cascading CrashLoopBackOff restarts across every replica.

## PodDisruptionBudget Configuration
To guarantee zero-downtime node drains during cluster upgrades, attach a `PodDisruptionBudget` (PDB) with `minAvailable: 2` or `maxUnavailable: 1` matching the deployment selector. Setting `minAvailable: 100%` or `maxUnavailable: 0` blocks voluntary node evictions indefinitely and stalls cluster autoscaler scale-down operations.

## Handling OOMKilled Exit Code 137
When a pod terminates with `Exit Code 137` (`OOMKilled`), the Linux kernel cgroup memory limit (`resources.limits.memory`) was exceeded. For RAG inference pods hosting `BAAI/bge-small-en-v1.5` and `ms-marco-MiniLM-L-6-v2`, set `OMP_NUM_THREADS=2` and `TOKENIZERS_PARALLELISM=false` to avoid excessive thread-arena RSS allocation, and keep `requests.memory` equal to `limits.memory` for Guaranteed QoS.

## Horizontal Pod Autoscaling on Custom Latency Metrics
CPU utilization alone is a poor autoscaling signal for I/O-bound vector database queries. Configure HPA v2 with a custom Prometheus adapter metric tracking `http_request_duration_seconds_bucket` p95 latency or in-flight request queue depth, paired with a 300-second `stabilizationWindowSeconds` on scale-down to prevent flapping.
