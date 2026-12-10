# Implementation status

Status reflects this checkout on 2026-12-11. “Implemented” means local application code exists; it does not imply real model benchmarks.

| Requirement | Status | Evidence / limitation |
|---|---|---|
| Analytical GQA-aware KV sizing and legacy cache inspection | Implemented | `src/memflow/cache.py`; tensor inspection requires a real tensor cache |
| Adaptive policies, prefill admission, future tokens, concurrency reservations | Implemented; inference wiring added | `src/memflow/controller.py` and `src/memflow/orchestration.py`; scratch/restore reserves are analytical until profiled |
| Measured-data linear regression and analytical fallback | Implemented | `src/memflow/prediction.py` and `training/train_memory_predictor.py`; no empirical data/model included, and AMC does not yet consume it |
| CPU/CUDA/MPS discovery | Implemented, best effort | `src/memflow/hardware.py`; optional `torch` / `psutil` improve readings |
| Fabric simulation | Implemented, simulated | `src/memflow/simulation.py`; no actual transfer measurement |
| Transformers full-cache baseline | Implemented, not run | `src/memflow/engine.py`; auto-selects CUDA, MPS or CPU; optional dependencies and model weights absent |
| FastAPI core endpoints | Partial | owner-scoped contexts, adaptive memory admission and routing for query batches, hardware, estimates, full-cache/SSE generation, cancellation, scheduler, and SQLite benchmark history; cache tensors are not persisted |
| React engineering dashboard | Partial | model load, full-cache benchmark, adaptive AMC/KVzip/RestoreKV query controls, actual-results charts; frontend build not verified |
| KVzip | Optional upstream integration implemented, not run | `src/memflow/research.py` calls KVPress 0.5.5; requested logical budget and actual tensor bytes are reported separately |
| RestoreKV inference/checkpoint | Optional upstream integration implemented, not run | KVPress Hugging Face adapter loader for Qwen3-8B/Llama 3.1 8B; local model/runtime absent |
| RestoreKV self-distillation training | Not implemented | Upstream recipe documented; needs compatible accelerator, teacher data and full project integration |
| Full-cache retrieval benchmark | Implemented, not run | Real generation, memory preflight, first-text latency, exact retrieval match, SQLite persistence; no model loaded here |
| KVzip/RestoreKV benchmark comparison | Partial | Adaptive route now chooses a backend and ratio from available memory; budget-matched repeated quality comparison/report generation remains |
| Native C++/CUDA | Not included | No profile indicates need; RestoreKV upstream CUDA kernel requires NVIDIA toolchain |

## Environment validation

Local environment is Apple Silicon M5 MacBook Air, 16 GB unified memory, Python 3.14.7. PyTorch, Transformers, FastAPI, NumPy, pytest, and scikit-learn were not installed during inspection. There is no NVIDIA CUDA device. The standalone RestoreKV repository documents PyTorch 2.8, CUDA 12.8, Transformers 4.51.3, FlashAttention 2.8 and a CUDA-built gather kernel. The inspected NVIDIA KVPress 0.5.5 metadata instead requires Transformers >=4.56,<5.3 and PEFT >=0.20; its RestoreKV source documents Hugging Face adapter loading for Qwen3-8B/Llama 3.1 8B. Its standalone evaluator lists Qwen3-4B/8B and Llama 3.1 8B. These are distinct environments; RestoreKV accuracy, adapter loading, real inference, and CUDA performance remain unverified here.

The dependency-free core suite has 19 tests and passed with Python's standard-library `unittest`. Pytest and the API dependencies are not installed in this workspace. The frontend build and lockfile generation could not be completed because npm registry access failed with a DNS resolution error; therefore frontend and API runtime behavior remain unverified locally. CI is configured to install these dependencies and build both components.

## Next research steps

1. Use a separate Python 3.11+ environment with the exact Transformers/PEFT ranges required by KVPress 0.5.5.
2. Load Qwen3-8B or Llama-3.1-8B-Instruct, then validate adapter downloads, cache positions/masks, and budget accounting on the query-batch endpoint.
3. Compare full cache, KVzip, and RestoreKV at equal *total* cache budgets; distinguish requested logical budget from backing tensor allocations.
4. Record raw per-run metadata and outputs before publishing aggregate quality, latency, and memory results.
