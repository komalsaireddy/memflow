# Changelog

## Unreleased

- Connected prefill-safe adaptive cache planning to multi-question inference and added measured decision details to the dashboard.
- Added concurrent-request and longest-question headroom to planning, with a KVzip fallback if RestoreKV's estimated reserve does not fit.
- Added an optional Transformers full-cache multi-question fallback and explicit CPU/CUDA/MPS device selection.
- Added separate prefill/decode forward timing to full-cache runs and HTTP-level API integration tests for CI.
- Exposed expected output length in the research dashboard so AMC can plan for the requested decode budget.
- Split research preflight into full-context construction and retained-cache decode peaks, aligning runtime admission with the adaptive route.
- Added a mocked KVPress handoff test for one shared context and a multi-question batch; upstream model behavior is still unverified.
- Lazy-loaded benchmark charts to reduce the dashboard's initial JavaScript bundle.
- Verified the adaptive API rejects a full-context prefill that exceeds available memory before inference starts.
- Made adaptive routing aware of KVPress import availability; it now uses full cache when compression dependencies are missing and rejects when full cache cannot fit.
- Expanded controller, scheduler, and full-cache fallback tests.

## 0.1.0 — 2026-12-10

- Initial memory sizing, prefill-aware admission controller, empirical linear predictor, resource discovery and isolated fabric simulator.
- Optional full-cache Transformers baseline and localhost API.
- Dashboard with actual host values and empty benchmark state.
- Optional KVzip and RestoreKV upstream KVPress integration added after the initial implementation.
