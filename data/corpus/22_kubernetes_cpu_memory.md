---
title: Kubernetes Memory Management and CPU Throttling
category: infrastructure
doc_id: kubernetes-cpu-memory
---

## CFS CPU Throttling on Python ML Pods
Setting tight `resources.limits.cpu` (such as `500m`) on multi-threaded PyTorch inference pods triggers Linux CFS quota throttling every 100 ms period, adding erratic 50–150 ms tail latency spikes even when node CPU is idle. Set `requests.cpu` accurately for scheduling and consider omitting `limits.cpu` or sizing generously for bursty CPU inference.

## Ephemeral Storage Eviction from Model Caches
Downloading HuggingFace weights into `/root/.cache/huggingface` inside the container writable layer consumes node ephemeral storage and triggers pod eviction (`DiskPressure`). Mount a dedicated `emptyDir` or read-only PVC baked with model artifacts and set `HF_HOME=/models/hf_cache`.

## Graceful Pod Termination with PreStop Hooks
During rolling updates, Kubernetes removes a pod's IP from Endpoints asynchronously while sending `SIGTERM` to Uvicorn. Without a 5-second `preStop: ["sleep", "5"]` hook, kube-proxy iptables rules on other nodes continue routing new search requests to the terminating pod, producing 502 errors.
