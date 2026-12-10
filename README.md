# MemFlow AI

MemFlow is a research-oriented inference engineering project for memory-aware LLM inference over repeated questions about shared context. It combines a prefill-safe adaptive cache router with upstream full-cache, KVzip, and RestoreKV paths, along with hardware discovery, an explicitly labeled interconnect simulator, a measured-data linear predictor, a localhost API, and an engineering dashboard.

**Research status:** the optional `research-kvpress` path calls NVIDIA KVPress 0.5.5's genuine `KVzipPress` and `RestoreKVPress`; it does not reimplement either paper. A reproducible CPU smoke script runs KVzip on a randomly initialized tiny Llama without downloading model weights. This verifies the upstream call path, not answer quality or RestoreKV adapter behavior. KVPress 0.5.5 masks evicted positions but retains the original K/V tensors, so MemFlow reports measured tensor bytes and does not claim physical memory savings from a retention ratio. No research benchmark or quality result has been fabricated.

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

The dashboard lives in `frontend/`; run `npm ci` then `npm run dev` there. It displays live host values, loads a model on demand, runs full-cache retrieval benchmarks, and submits multi-question adaptive/KVzip/RestoreKV batches. Users can set the expected output length and optional AMC memory cap, both of which affect adaptive planning. Adaptive mode only spends a memory-savings budget on a backend with validated physical K/V compaction. KVPress 0.5.5 does not shrink its reference cache tensors, so it chooses full cache when the full peak fits and rejects otherwise. `package-lock.json` pins the full dependency graph for repeatable installs.

For a separate NVIDIA KVPress research environment, use Python 3.11 on a Linux CUDA host and run `scripts/setup_kvpress_cuda.sh`. It installs the pinned PyTorch 2.8 CUDA 12.8 wheel, KVPress 0.5.5 and the API, then checks the runtime without downloading model weights. The current KVPress RestoreKV adapters support Qwen3-8B and Llama-3.1-8B-Instruct; Qwen3-4B's paper checkpoint uses the authors' separate standalone environment and is not a drop-in KVPress adapter.

To rerun the real KVPress CPU integration smoke without model weights, create a separate environment because the research extra uses a different Transformers range:

```sh
python3 -m venv .venv-kvpress
source .venv-kvpress/bin/activate
pip install -e '.[research-kvpress]'
python scripts/smoke_kvpress_cpu.py
```

To run the API with a small pretrained model on a Mac, install Python 3.13, then use the normal inference environment (do not install the KVPress extra into it):

```sh
python3.13 -m venv .venv
source .venv/bin/activate
pip install -e '.[api,inference]'
memflow serve
```

In another terminal, run `python scripts/demo_memflow.py` to load Qwen3-0.6B, create a shared context, ask two questions, and print the chosen route and memory explanation. The first request downloads the model weights from Hugging Face. Use `--model` or `--device` to change the defaults. To perform the calls manually instead, load the model, create a context, and send its `context_id` to the query endpoint:

```sh
curl -sS http://127.0.0.1:8000/api/v1/models/load \
  -H 'Content-Type: application/json' \
  -d '{"model_id":"Qwen/Qwen3-0.6B","device":"auto"}'

curl -sS http://127.0.0.1:8000/api/v1/contexts \
  -H 'Content-Type: application/json' \
  -d '{"text":"MemFlow checks the full context and future output against available memory before inference.","owner":"local"}'
```

Copy `context_id` from the second response into this request:

```sh
curl -sS http://127.0.0.1:8000/api/v1/cache/optimise \
  -H 'Content-Type: application/json' \
  -d '{"context_id":"PASTE_CONTEXT_ID","owner":"local","questions":["What does MemFlow check before inference?","How many questions can share the context?"],"method":"adaptive","max_new_tokens":64}'
```

On the local KVPress 0.5.5 reference path, adaptive mode will use full cache if its budget fits and reject if it does not; explicit KVzip/RestoreKV calls are research runs and are also preflighted as full physical-cache allocations.

## Design

- Cache sizes use `2 × layers × KV heads × head dimension × tokens × batch × bytes/element`; grouped-query attention uses KV heads, not query heads.
- The controller estimates context, longest question, future output, concurrent requests, scratch space, and RestoreKV reserve before selecting an adaptive route. An importable compression press is not treated as a memory-saving backend unless physical K/V compaction is validated. KVPress 0.5.5 keeps the original cache tensors and masks evicted positions, so AMC currently uses full cache only if its budget fits and otherwise rejects before inference. Scratch and restore reserves are analytical and need calibration on supported hardware.
- The optional memory predictor trains from measured observations only. AMC loads it only when the artifact has the expected feature schema, at least ten held-out validation samples, and validation MAE/RMSE no worse than the analytical baseline; otherwise it reports the reason and uses analytical admission. No measurement dataset or trained model is bundled.
- The fabric simulator is separate from inference and labels every output `SIMULATED`.
- The `TransformersEngine` is a full-cache baseline with CPU/CUDA/MPS device selection and token streaming. If KVPress is absent, its multi-question fallback re-prefills the context for every question and labels that behavior; compression methods require KVPress.
- The `research-kvpress` extra pins KVPress 0.5.5. Its reference presses provide logical attention masking but do not free the original K/V tensor storage; explicit KVzip/RestoreKV requests are preflighted against full physical-cache size. Install it in a separate environment: its dependency range conflicts with the pinned Transformers 4.51.3 baseline extra.
- `POST /api/v1/cache/optimise` accepts a context ID and a batch of questions. KVPress prefills once, applies logical evictions, then answers the supplied questions against that cache. In KVPress 0.5.5 those evictions mask attention positions without freeing the original K/V tensor storage. Cache tensors are scoped to the call; MemFlow does not persist GPU cache objects across requests.
- `training/train_memory_predictor.py` trains and evaluates a linear memory predictor from separate measurement CSVs. CUDA benchmark runs record peak allocated memory above the resident baseline for this target; CPU/MPS report that CUDA-specific value as unavailable. AMC can opt into a supplied model/report pair with `MEMFLOW_PREDICTOR_PATH` and `MEMFLOW_PREDICTOR_REPORT` after they pass held-out validation.

## Development

```sh
pip install -e '.[test]'
python -m pytest
```

See [Implementation status](docs/IMPLEMENTATION_STATUS.md) for verified and outstanding requirements, and [Hardware compatibility](docs/HARDWARE_COMPATIBILITY.md) for the local environment and research profile.
For a short talk track and demo sequence, see [Presentation guide](docs/PRESENTATION.md).

## References

- Baek, Shin & Kong, [RestoreKV (2026)](https://arxiv.org/abs/2608.01247), [official code](https://github.com/cvsp-lab/RestoreKV), MIT. RestoreKV inference uses the NVIDIA KVPress integration and matching Hugging Face adapters; upstream warns its training `.pt` checkpoints and KVPress adapter weights are distinct formats.
- Kim et al., [KVzip (NeurIPS 2025)](https://arxiv.org/abs/2505.23416), [official code](https://github.com/snu-mllab/KVzip), MIT.
- [NVIDIA KVPress](https://github.com/NVIDIA/kvpress) provides the recommended RestoreKV inference integration.

## License

MemFlow original code is MIT. See [third-party notices](THIRD_PARTY_NOTICES.md); model, adapter, dataset, and upstream artifact terms remain separate.
