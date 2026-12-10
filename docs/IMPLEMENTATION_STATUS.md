# Implementation status

Status reflects this checkout on 2026-12-11. “Implemented” means local application code exists; it does not imply real model benchmarks.

| Requirement | Status | Evidence / limitation |
|---|---|---|
| Analytical GQA-aware KV sizing and legacy cache inspection | Implemented | `src/memflow/cache.py`; tensor inspection requires a real tensor cache |
| Adaptive policies, prefill admission, future tokens, concurrency reservations | Implemented with physical-backend guard | `src/memflow/controller.py` and `src/memflow/orchestration.py`; KVPress 0.5.5 is not treated as memory-saving because it masks positions without shrinking K/V tensors; adaptive mode uses full cache if it fits, otherwise rejects. Scratch/restore reserves remain analytical |
| Measured-data linear regression and analytical fallback | Implemented; opt-in inference wiring added | `src/memflow/prediction.py`, `training/train_memory_predictor.py`, and `/api/v1/cache/optimise`; schema, sample-count, held-out MAE/RMSE checks gate loading; no empirical data/model is included |
| CPU/CUDA/MPS discovery | Implemented, best effort | `src/memflow/hardware.py`; optional `torch` / `psutil` improve readings |
| Fabric simulation | Implemented, simulated | `src/memflow/simulation.py`; no actual transfer measurement |
| Transformers full-cache baseline | Implemented, not run | `src/memflow/engine.py`; auto-selects CUDA, MPS or CPU; optional dependencies and model weights absent |
| FastAPI core endpoints | Partial | owner-scoped contexts, adaptive memory admission and routing for query batches, hardware, estimates, full-cache/SSE generation, cancellation, scheduler, and SQLite benchmark history; 8 HTTP integration tests pass in the isolated API environment |
| React engineering dashboard | Partial | model load, full-cache benchmark, adaptive AMC/KVzip/RestoreKV query controls, configurable output budget, lazy-loaded actual-results charts; `npm ci` and production build pass, but browser interaction is not tested |
| KVzip | Optional upstream integration exercised on a tiny random CPU model; no physical memory saving | `src/memflow/research.py` calls KVPress 0.5.5; a local smoke run used a randomly initialized two-layer Llama and two questions, and inspected returned cache tensors. Upstream source records masked positions while leaving original K/V storage allocated. Answer quality, pretrained-model behavior, and CUDA remain unverified |
| RestoreKV inference/checkpoint | Optional upstream integration implemented, not run; not eligible for memory-saving routing | KVPress Hugging Face adapter loader for Qwen3-8B/Llama 3.1 8B; reference press inherits KVzip's mask-based tensor behavior; adapter loading and learned restoration quality remain unverified |
| RestoreKV self-distillation training | Not implemented | Upstream recipe documented; needs compatible accelerator, teacher data and full project integration |
| Full-cache retrieval benchmark | Implemented, not run | Real generation, memory preflight, separately timed prefill/decode forwards, TTFT, exact retrieval match, CUDA peak allocated-memory delta above resident baseline, SQLite persistence; no model loaded here |
| KVzip/RestoreKV benchmark comparison | Partial | Adaptive route now chooses a backend and ratio from available memory; budget-matched repeated quality comparison/report generation remains |
| Native C++/CUDA | Not included | No profile indicates need; RestoreKV upstream CUDA kernel requires NVIDIA toolchain |

## Environment validation

Local environment is Apple Silicon M5 MacBook Air, 16 GB unified memory, Python 3.14.7. The system Python did not have PyTorch, Transformers, FastAPI, NumPy, pytest, or scikit-learn installed during inspection. A disposable environment was later created with the pinned API/test/lint extras for integration validation. There is no NVIDIA CUDA device. The standalone RestoreKV repository documents PyTorch 2.8, CUDA 12.8, Transformers 4.51.3, FlashAttention 2.8 and a CUDA-built gather kernel. The inspected NVIDIA KVPress 0.5.5 metadata instead requires Transformers >=4.56,<5.3 and PEFT >=0.20; its RestoreKV source documents Hugging Face adapter loading for Qwen3-8B/Llama 3.1 8B. Its standalone evaluator lists Qwen3-4B/8B and Llama 3.1 8B. These are distinct environments; RestoreKV accuracy, adapter loading, real inference, and CUDA performance remain unverified here.

The core and HTTP suites have 35 tests and pass together with Python 3.14 in an isolated environment using the pinned API and test extras. HTTP coverage includes context ownership and cleanup, structured errors, estimates, simulation, adaptive route handoff, and rejection of an oversized context before inference. Core tests verify that unavailable or non-compacting KVPress backends are not selected for adaptive memory savings, the generic preflight accounts for full prefill and decode budgets, and MemFlow hands a shared context and multiple questions to one KVPress pipeline call while budgeting its full physical cache. A separate smoke run executed KVPress 0.5.5 KVzip on a randomly initialized two-layer Llama on CPU; it answered two tiny questions and exposed the cache tensor shapes/bytes. That run caught and fixed a real pipeline invocation bug. The smoke required a process-local compatibility shim because `fire==0.6.0` imports the removed Python 3.14 `pipes` module; the project does not apply that shim. The run reports a Starlette deprecation warning about its current TestClient integration with HTTPX; it does not affect test results. Ruff's configured F-check and Python compilation also pass. `npm ci` and the production frontend build pass with the generated lockfile; Recharts is now lazy-loaded, producing a 199 kB initial bundle and a separate 408 kB chart chunk. Browser interaction remains unverified locally. CI now uses `npm ci` to verify the lockfile.

## Next research steps

1. Use a separate Python 3.11+ environment with the exact Transformers/PEFT ranges required by KVPress 0.5.5.
2. Load Qwen3-8B or Llama-3.1-8B-Instruct, then validate adapter downloads, cache positions/masks, and budget accounting on the query-batch endpoint.
3. Compare full cache, KVzip, and RestoreKV at equal *total* cache budgets; distinguish requested logical budget from backing tensor allocations.
4. Record raw per-run metadata and outputs before publishing aggregate quality, latency, and memory results.
