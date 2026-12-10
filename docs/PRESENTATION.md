# MemFlow AI: short project presentation

## One-sentence summary

MemFlow is an inference-systems prototype that estimates whether a shared-context LLM request can fit in memory before running it, then selects a supported cache path or rejects the request safely.

## Five-minute talk track

### 1. The problem

When several questions refer to one long document, repeatedly prefilling the document costs time and keeps a large key/value (KV) cache in memory. Cache eviction can lower the retained attention state, but the first full-context prefill still has to fit. A planner that considers only the final cache can admit a request that fails before answering anything.

### 2. What MemFlow adds

The Adaptive Memory Controller estimates KV size from model layers, KV heads, head dimension, precision, prompt length, output length, concurrent requests, and safety reserves. It checks the full prefill peak before selecting a path. On the current KVPress 0.5.5 reference implementation, it chooses full cache if the full request fits and rejects otherwise, because that version masks evicted positions without releasing the original K/V tensors.

### 3. What is implemented

- A Transformers inference engine with model loading, generation, streaming, and prefill/decode timing.
- KV-cache sizing and tensor inspection, including grouped-query attention.
- A memory admission controller, request scheduler, API, dashboard, benchmark store, and clearly labeled fabric simulator.
- An upstream KVzip integration and RestoreKV adapter path; MemFlow does not claim to reimplement either research method.

### 4. What has actually been verified

- 35 Python tests pass; Ruff and the frontend production build pass.
- A CPU smoke test ran upstream KVPress KVzip on a randomly initialized two-layer Llama and two questions. It verified integration and cache tensor measurement, not answer quality.
- The small pretrained-model demo is available as `python scripts/demo_memflow.py` after starting the API. Model weights must download successfully first.

### 5. What remains

No pretrained-model inference or RestoreKV adapter quality run has been completed here. CUDA validation requires an NVIDIA GPU. Budget-matched full-cache/KVzip/RestoreKV quality and performance comparisons remain future work. The project is a systems prototype with a verified integration smoke, not a complete RestoreKV reproduction or a measured performance result.

## Live demo

1. Start the API with the setup commands in the README.
2. In a second terminal run `python scripts/demo_memflow.py`.
3. Show the selected method, admission estimate, memory semantics, and two answers.
4. Explain that adaptive mode rejects if full physical-cache memory does not fit. The returned retention target is not presented as physical memory saved.
5. For the research integration smoke, activate the separate KVPress environment and run `python scripts/smoke_kvpress_cpu.py`; explain that its weights are random and it makes no quality claim.

## Likely questions

**Is this a complete reproduction of RestoreKV?**

No. It calls the upstream KVPress integration, but compatible trained adapters and RestoreKV answer quality have not been validated. RestoreKV training is not implemented.

**Why does adaptive mode reject instead of compressing?**

The pinned KVPress 0.5.5 reference presses mask positions but retain their K/V tensors. Counting those masks as freed memory would make admission unsafe. A physically compacting backend must be measured before AMC can budget a smaller cache.

**What is MemFlow's contribution?**

The intended systems contribution is prefill-aware admission and routing for repeated questions over shared context, with memory estimates, concurrency reservations, and explicit backend capability checks. Novelty against other adaptive cache systems still needs a literature review.

**What is needed for the next research result?**

A compatible NVIDIA CUDA environment, supported pretrained model and RestoreKV adapter, then repeated budget-matched runs that record outputs, quality, cache storage, latency, and memory.
