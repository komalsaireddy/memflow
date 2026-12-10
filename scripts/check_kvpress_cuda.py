"""Verify the optional CUDA/KVPress runtime without loading model weights."""

from __future__ import annotations

import argparse
import importlib.metadata
import sys

from memflow.research import SUPPORTED_RESTOREKV_KVPRESS_MODELS


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    args = parser.parse_args()
    try:
        import torch
        import kvpress
        from kvpress.presses.kvzip_press import KVzipPress
        from kvpress.presses.restorekv_press import RestoreKVPress
    except ImportError as exc:
        print(f"Missing research dependency: {exc}", file=sys.stderr)
        return 2

    if not torch.cuda.is_available():
        print("PyTorch installed, but no CUDA device is available.", file=sys.stderr)
        return 2
    model_name = args.model.rstrip("/").split("/")[-1]
    if model_name not in SUPPORTED_RESTOREKV_KVPRESS_MODELS:
        supported = ", ".join(sorted(SUPPORTED_RESTOREKV_KVPRESS_MODELS))
        print(f"RestoreKV adapter not supported for {args.model}; supported: {supported}",
              file=sys.stderr)
        return 2

    print(f"Python: {sys.version.split()[0]}")
    print(f"PyTorch: {torch.__version__} (CUDA {torch.version.cuda})")
    print(f"CUDA device: {torch.cuda.get_device_name(0)}")
    for package in ("transformers", "peft", "kvpress"):
        try:
            version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            version = "missing"
        print(f"{package}: {version}")
    print(f"KVzipPress import: {KVzipPress.__name__}")
    print(f"RestoreKVPress import: {RestoreKVPress.__name__}")
    print(f"RestoreKV model mapping: {args.model}")
    print("No model or adapter weights were downloaded by this check.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
