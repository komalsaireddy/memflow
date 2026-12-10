"""Reproducible synthetic retrieval benchmark for an actually loaded model."""

from __future__ import annotations
import platform
import statistics
import time
import uuid
import os
from datetime import datetime, timezone
from typing import Any


def _make_retrieval_prompt(tokenizer: Any, target_tokens: int, repetition: int) -> tuple[str, int, str]:
    answer = f"cobalt-{repetition:04d}-willow"
    fact = f"Record {repetition:04d}: the vault access phrase is {answer}."
    question = f"What is the vault access phrase in record {repetition:04d}? Reply with the phrase."
    prefix = "Use the document to answer the question.\n\nDocument:\n"
    suffix = f"\n\nQuestion: {question}\nAnswer:"
    body_ids = tokenizer.encode(fact, add_special_tokens=False)
    filler_ids = tokenizer.encode(" General background information follows. The system stores records securely.",
                                  add_special_tokens=False)
    fixed = len(tokenizer.encode(prefix + suffix, add_special_tokens=False)) + len(body_ids)
    needed = max(0, target_tokens - fixed)
    filler = (filler_ids * (needed // max(1, len(filler_ids)) + 2))[:needed]
    document_ids = filler + body_ids
    document = tokenizer.decode(document_ids, skip_special_tokens=True)
    prompt = prefix + document + suffix
    actual_tokens = len(tokenizer.encode(prompt, add_special_tokens=False))
    return prompt, actual_tokens, answer


def _peak_process_memory_bytes() -> int | None:
    try:
        import resource
        value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return value if platform.system() == "Darwin" else value * 1024
    except (ImportError, AttributeError, OSError):
        return None


def _available_memory_bytes(engine: Any) -> int | None:
    try:
        import torch
        device = next(engine.model.parameters()).device
        if device.type == "cuda":
            return int(torch.cuda.mem_get_info(device)[0])
        if device.type == "mps":
            free_system = None
            try:
                import psutil
                free_system = int(psutil.virtual_memory().available)
            except ImportError:
                pass
            cap = int(torch.mps.recommended_max_memory()) - int(torch.mps.current_allocated_memory())
            return min(free_system, cap) if free_system is not None else max(0, cap)
    except (ImportError, StopIteration, AttributeError, RuntimeError):
        pass
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except ImportError:
        try:
            return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
        except (AttributeError, OSError, ValueError):
            return None


def _preflight(engine: Any, maximum_context: int, max_new_tokens: int,
               scratch_factor: float = 0.25, minimum_scratch_bytes: int = 512 * 1024**2,
               retention_ratio: float = 1.0, restore_pass_factor: float = 0.0,
               minimum_restore_pass_bytes: int = 0,
               safety_margin: float = 0.15) -> dict[str, int | float]:
    from .cache import config_from_hf, estimate_kv_bytes
    config = engine.model.config
    max_positions = next((getattr(config, key) for key in
        ("max_position_embeddings", "max_sequence_length", "n_positions")
        if getattr(config, key, None)), None)
    requested = maximum_context + max_new_tokens
    if max_positions and requested > int(max_positions):
        raise ValueError(f"Requested {requested} tokens exceed model context limit {max_positions}")
    parameter = next(engine.model.parameters())
    cache_conf = config_from_hf(config, int(parameter.element_size()))
    kv_bytes = estimate_kv_bytes(cache_conf, requested, 1)
    if (scratch_factor < 0 or minimum_scratch_bytes < 0 or restore_pass_factor < 0
            or minimum_restore_pass_bytes < 0):
        raise ValueError("Preflight scratch estimates must be non-negative")
    if not 0.05 <= retention_ratio <= 1.0:
        raise ValueError("retention_ratio must be in [0.05, 1]")
    if not 0 <= safety_margin < 1:
        raise ValueError("safety_margin must be in [0, 1)")
    scratch_reserve = max(minimum_scratch_bytes, int(kv_bytes * scratch_factor))
    prefill_kv_bytes = estimate_kv_bytes(cache_conf, maximum_context, 1)
    restore_reserve = max(minimum_restore_pass_bytes, int(kv_bytes * restore_pass_factor))
    prefill_peak = int((prefill_kv_bytes + scratch_reserve + restore_reserve)
                       * (1 + safety_margin))
    decode_cache_bytes = int(kv_bytes * retention_ratio)
    decode_peak = decode_cache_bytes + scratch_reserve
    estimated_peak = max(prefill_peak, decode_peak)
    available = _available_memory_bytes(engine)
    if available is None:
        raise MemoryError("Cannot determine free memory; refusing to start an unbounded model benchmark")
    safe_available = int(available * (1 - safety_margin))
    if estimated_peak > safe_available:
        raise MemoryError(f"Estimated inference peak is {estimated_peak:,} bytes; "
                          f"only {safe_available:,} bytes remain after the safety margin")
    return {"estimated_kv_bytes": kv_bytes, "prefill_kv_bytes": prefill_kv_bytes,
            "retained_decode_cache_bytes": decode_cache_bytes,
            "scratch_reserve_bytes": scratch_reserve,
            "restore_pass_reserve_bytes": restore_reserve,
            "estimated_prefill_peak_bytes": prefill_peak,
            "estimated_decode_peak_bytes": decode_peak,
            "estimated_peak_bytes": estimated_peak,
            "safety_margin": safety_margin,
            "available_before_run_bytes": available,
            "safe_available_bytes": safe_available}


def run_retrieval_benchmark(engine: Any, context_lengths: list[int], repeats: int = 3,
                            max_new_tokens: int = 48) -> dict[str, Any]:
    """Run a real full-cache model benchmark; no compressed method is simulated."""
    if not context_lengths or any(length < 8 or length > 1_000_000 for length in context_lengths):
        raise ValueError("context_lengths must contain values from 8 to 1,000,000 tokens")
    if repeats < 1 or repeats > 20:
        raise ValueError("repeats must be between 1 and 20")
    if max_new_tokens < 1 or max_new_tokens > 256:
        raise ValueError("max_new_tokens must be between 1 and 256")
    memory_plan = _preflight(engine, max(context_lengths), max_new_tokens)
    try:
        import torch
        if next(engine.model.parameters()).device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
    except (ImportError, StopIteration, AttributeError, RuntimeError):
        pass
    rows = []
    for target in context_lengths:
        timings, correct, observed_contexts, output_counts = [], 0, [], []
        ttfts, prefill_times, decode_times, per_token_times, memory_deltas = [], [], [], [], []
        for repetition in range(repeats):
            prompt, _, answer = _make_retrieval_prompt(engine.tokenizer, target, repetition)
            if hasattr(engine, "profile_generate"):
                profile = engine.profile_generate(prompt, max_new_tokens=max_new_tokens,
                                                  do_sample=False)
                generated_text = profile["text"]
                elapsed = profile["end_to_end_wall_seconds"]
                ttfts.append(profile["time_to_first_token_seconds"])
                prefill_times.append(profile["prefill_forward_seconds"])
                decode_times.append(profile["decode_forward_seconds"])
                per_token_times.append(profile["mean_decode_forward_seconds_per_token"])
                if profile.get("peak_device_allocated_delta_bytes") is not None:
                    memory_deltas.append(profile["peak_device_allocated_delta_bytes"])
            else:
                started = time.perf_counter()
                pieces = []
                first_chunk_time = None
                for piece in engine.stream_generate(prompt, max_new_tokens=max_new_tokens, do_sample=False):
                    if piece and first_chunk_time is None:
                        first_chunk_time = time.perf_counter() - started
                    pieces.append(piece)
                elapsed = time.perf_counter() - started
                generated_text = "".join(pieces)
                ttfts.append(first_chunk_time if first_chunk_time is not None else elapsed)
            generated_tokens = len(engine.tokenizer.encode(generated_text, add_special_tokens=False))
            actual_prompt_tokens = len(engine.tokenizer(prompt, return_tensors="pt")["input_ids"][0])
            timings.append(elapsed)
            observed_contexts.append(actual_prompt_tokens)
            output_counts.append(generated_tokens)
            correct += int(answer.lower() in generated_text.lower())
        rows.append({"requested_context_tokens": target,
            "mean_actual_prompt_tokens": round(statistics.mean(observed_contexts), 2),
            "mean_end_to_end_seconds": statistics.mean(timings),
            "p50_end_to_end_seconds": statistics.median(timings),
            "mean_time_to_first_token_seconds": statistics.mean(ttfts),
            "mean_time_to_first_text_seconds": statistics.mean(ttfts),
            "mean_prefill_forward_seconds": statistics.mean(prefill_times) if prefill_times else None,
            "mean_decode_forward_seconds": statistics.mean(decode_times) if decode_times else None,
            "mean_decode_forward_seconds_per_token": statistics.mean(per_token_times) if per_token_times else None,
            "mean_peak_device_allocated_delta_bytes": statistics.mean(memory_deltas) if memory_deltas else None,
            "mean_output_tokens_per_second": statistics.mean(
                (tokens / elapsed if elapsed else 0) for tokens, elapsed in zip(output_counts, timings)),
            "exact_retrieval_accuracy": correct / repeats,
            "trials": repeats})
    try:
        import torch
        device = next(engine.model.parameters()).device
        if device.type == "cuda":
            memory = int(torch.cuda.max_memory_allocated(device))
        else:
            memory = None
    except (ImportError, StopIteration, AttributeError, RuntimeError):
        memory = None
    return {"benchmark_id": str(uuid.uuid4()),
        "started_at": datetime.now(timezone.utc).isoformat(), "model_id": engine.model_id,
        "method": "full-cache baseline", "status": "completed", "measured": True,
        "workload": "synthetic key-value retrieval", "context_results": rows,
        "peak_device_allocated_bytes": memory,
        "process_peak_rss_bytes_since_start": _peak_process_memory_bytes(),
        "memory_preflight": memory_plan,
        "hardware": platform.platform(), "generation_config": {"do_sample": False,
            "max_new_tokens": max_new_tokens},
        "limitations": ["full-cache baseline only", "latency includes prefill and decoding",
            "first-text latency is not a pure prefill measurement",
            "CUDA memory delta is allocated-memory peak above resident baseline; this is not host or reserved memory",
            "synthetic retrieval is not a general quality benchmark"]}
