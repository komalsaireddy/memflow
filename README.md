# MemFlow AI

MemFlow is a research-oriented inference engineering project for reasoning about LLM KV-cache memory and making prefill-aware cache budget decisions. The initial implementation contains a dependency-free estimator, adaptive admission controller, host discovery, an explicitly labeled interconnect simulator, a measured-data linear predictor, an optional Transformers full-cache baseline, a localhost FastAPI service, and an empty-state React dashboard.

**Research status:** the optional `research-kvpress` path calls NVIDIA KVPress 0.5.5's genuine `KVzipPress` and `RestoreKVPress`; it does not reimplement either paper. The local machine lacks that stack and model adapters, so the research calls have not been executed here. Requested logical budget is reported separately from backing tensor bytes. No research benchmark or quality result has been fabricated.

## Quick start

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[api,test]'
memflow hardware
memflow estimate-cache --layers 32 --kv-heads 8 --head-dim 128 --tokens 8192 --bytes-per-element 2
memflow serve
```

Open `http://127.0.0.1:8000/docs` for API docs. For the optional Transformers baseline, use Python 3.11–3.13 and install `pip install -e '.[api,inference]'`, then `POST /api/v1/models/load` with a model ID. The pinned PyTorch baseline is not verified for Python 3.14. Model access, memory needs, and model-weight terms are controlled by the upstream model licence and hardware. The process only loads weights after this explicit request. RestoreKV's standalone repository and KVPress integration document different Transformers dependency ranges; keep those research environments separate from the pinned baseline environment.

The dashboard lives in `frontend/`; run `npm install` then `npm run dev` there. It displays live host values, loads a model on demand, runs full-cache retrieval benchmarks, and submits multi-question KVzip/RestoreKV batches when research dependencies and a supported adapter are installed. Dependency versions are pinned in `package.json`; a generated lockfile is not included yet because registry DNS was unavailable during setup.

## Design

- Cache sizes use `2 × layers × KV heads × head dimension × tokens × batch × bytes/element`; grouped-query attention uses KV heads, not query heads.
- The controller reserves the full context prefill peak and future decode cache before considering final retained-cache budgets. Its built-in ratios are decision candidates, not a claim that MemFlow can execute compression at those ratios.
- The model predictor only trains from supplied observations; analytical estimates remain the conservative fallback.
- The fabric simulator is separate from inference and labels every output `SIMULATED`.
- The `TransformersEngine` is a normal full-cache baseline. It is not KVzip, RestoreKV, or a streaming implementation.
- The `research-kvpress` extra pins KVPress 0.5.5. Install it in a separate environment: its dependency range conflicts with the pinned Transformers 4.51.3 baseline extra.
- `POST /api/v1/cache/optimise` accepts a context ID and a batch of questions. KVPress prefills and compresses the context once, then answers the supplied questions against that cache. Cache tensors are scoped to the call; MemFlow does not persist GPU cache objects across requests.
- `training/train_memory_predictor.py` trains and evaluates a linear memory predictor from separate measurement CSVs. The model is not enabled in AMC until a measured workload dataset is supplied and validated.

## Development

```sh
pip install -e '.[test]'
python -m pytest
```

See [Implementation status](docs/IMPLEMENTATION_STATUS.md) for verified and outstanding requirements, and [Hardware compatibility](docs/HARDWARE_COMPATIBILITY.md) for the local environment and research profile.

## References

- Baek, Shin & Kong, [RestoreKV (2026)](https://arxiv.org/abs/2608.01247), [official code](https://github.com/cvsp-lab/RestoreKV), MIT. RestoreKV inference uses the NVIDIA KVPress integration and matching Hugging Face adapters; upstream warns its training `.pt` checkpoints and KVPress adapter weights are distinct formats.
- Kim et al., [KVzip (NeurIPS 2025)](https://arxiv.org/abs/2505.23416), [official code](https://github.com/snu-mllab/KVzip), MIT.
- [NVIDIA KVPress](https://github.com/NVIDIA/kvpress) provides the recommended RestoreKV inference integration.

## License

MemFlow original code is MIT. See [third-party notices](THIRD_PARTY_NOTICES.md); model, adapter, dataset, and upstream artifact terms remain separate.
