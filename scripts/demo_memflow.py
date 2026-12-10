"""Run a small pretrained-model demo against a local MemFlow API server."""

from __future__ import annotations

import argparse
import json
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def post_json(base_url: str, path: str, payload: dict, timeout: int = 1800) -> dict:
    request = Request(
        f"{base_url.rstrip('/')}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"MemFlow returned HTTP {exc.code}: {detail}") from exc
    except URLError as exc:
        raise RuntimeError(f"Cannot reach MemFlow at {base_url}: {exc.reason}") from exc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args()

    try:
        loaded = post_json(args.url, "/api/v1/models/load", {
            "model_id": args.model,
            "device": args.device,
        })
        context = post_json(args.url, "/api/v1/contexts", {
            "text": (
                "MemFlow estimates the full context prefill, future generated tokens, "
                "and memory safety reserves before choosing an inference route. "
                "Its current KVPress reference path applies logical attention masks "
                "but does not physically shrink K/V tensors."
            ),
            "owner": "memflow-demo",
        })
        result = post_json(args.url, "/api/v1/cache/optimise", {
            "context_id": context["context_id"],
            "owner": "memflow-demo",
            "questions": [
                "What does MemFlow estimate before choosing a route?",
                "Does the current KVPress path physically shrink the cache tensors?",
            ],
            "method": "adaptive",
            "max_new_tokens": args.max_new_tokens,
        })
    except (RuntimeError, KeyError, ValueError) as exc:
        print(f"Demo failed: {exc}", file=sys.stderr)
        return 1

    decision = result.get("adaptive_decision", {})
    summary = {
        "loaded_model": loaded.get("loaded", args.model),
        "chosen_method": result.get("method"),
        "cache_reuse": result.get("cache_reuse"),
        "memory_semantics": result.get("memory_semantics"),
        "estimated_peak_bytes": decision.get("estimated_prefill_peak_bytes"),
        "decision_reason": decision.get("reason"),
        "answers": result.get("answers", []),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
