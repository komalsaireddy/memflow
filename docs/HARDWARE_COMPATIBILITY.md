# Hardware compatibility

## Local development host

Apple Silicon M5 MacBook Air, 16 GB unified memory, Python 3.14.7. No NVIDIA GPU. In the inspected environment, Torch, Transformers, FastAPI, NumPy, pytest and scikit-learn were absent. The dependency-free estimator/controller/simulator can run with Python 3.11+. The engine now selects PyTorch MPS when available and defaults to float16 there, but this path has not been run in this checkout. MPS does not execute RestoreKV's CUDA gather extension. Network DNS restrictions also prevented npm dependency resolution, so the dashboard build could not be checked locally.

## RestoreKV research profile

The RestoreKV research repository documents PyTorch 2.8 / CUDA 12.8, `transformers==4.51.3`, FlashAttention 2.8, and an `nvcc`-built cache gather kernel. Its own evaluator lists `.pt` adapter pairings for Qwen3-4B, Qwen3-8B, and Llama-3.1-8B-Instruct. The inspected NVIDIA KVPress 0.5.5 metadata requires Transformers >=4.56,<5.3 and PEFT >=0.20; its `RestoreKVPress` source describes Hugging Face adapter IDs for Qwen3-8B and Llama-3.1-8B-Instruct. Do not combine these environments blindly or infer Qwen3-4B works through KVPress from the standalone evaluator's table. The `.pt` checkpoints and KVPress adapter files are distinct formats. Llama weights may require accepted model terms/login. Compatibility outside the exact upstream pairings is not claimed.

For the MemFlow KVPress path, `scripts/setup_kvpress_cuda.sh` creates an isolated Python 3.11 environment, installs PyTorch 2.8/CUDA 12.8 and KVPress 0.5.5, and runs a CUDA/import/model-support preflight without loading weights. This automates environment setup; it does not establish adapter correctness or paper reproduction. The Qwen3-4B reproduction path remains the upstream standalone evaluator and is not wired into MemFlow's API.

## CPU baseline

Install `.[inference]` and choose a model small enough for available RAM. Model loading is explicit. No model download or multi-gigabyte weight transfer occurs during CI.
