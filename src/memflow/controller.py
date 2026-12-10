"""Admission control and deterministic policies for prefill-aware KV budgeting."""

from dataclasses import dataclass
from enum import Enum
from .cache import CacheConfig, estimate_kv_bytes


class Policy(str, Enum):
    QUALITY = "quality"
    PERFORMANCE = "performance"
    MEMORY_SAVING = "memory-saving"
    ADAPTIVE = "adaptive"


@dataclass(frozen=True)
class Workload:
    context_tokens: int
    max_new_tokens: int
    batch_size: int = 1
    concurrent_requests: int = 1
    model_bytes: int = 0
    scratch_bytes: int = 0
    restore_pass_bytes: int = 0
    available_bytes: int = 0
    user_budget_bytes: int | None = None
    safety_margin: float = 0.15
    policy: Policy = Policy.ADAPTIVE
    # Means physical cache compaction is validated, not merely that an import works.
    kvzip_supported: bool = False
    restore_supported: bool = False
    historical_latency_ms: float | None = None
    latency_target_ms: float | None = None

    def __post_init__(self) -> None:
        if self.context_tokens < 1 or self.max_new_tokens < 0 or self.batch_size < 1 or self.concurrent_requests < 1:
            raise ValueError("Invalid token or concurrency count")
        if min(self.model_bytes, self.scratch_bytes, self.restore_pass_bytes, self.available_bytes) < 0:
            raise ValueError("Memory sizes cannot be negative")
        if self.user_budget_bytes is not None and self.user_budget_bytes <= 0:
            raise ValueError("User memory budget must be positive")
        if self.safety_margin < 0 or self.safety_margin >= 1:
            raise ValueError("safety_margin must be in [0, 1)")


@dataclass(frozen=True)
class Decision:
    admitted: bool
    compression_required: bool
    retention_ratio: float | None
    use_restore: bool
    queue: bool
    cpu_offload: bool
    estimated_prefill_peak_bytes: int
    estimated_final_cache_bytes: int | None
    reason: str


RETENTION_RATIOS = (1.0, 0.5, 0.4, 0.25, 0.2, 0.1, 0.05)


def choose_configuration(config: CacheConfig, request: Workload) -> Decision:
    """Select a budget only after ensuring the initial uncompressed prefill can fit."""
    live_requests = request.concurrent_requests
    full_cache = estimate_kv_bytes(config, request.context_tokens + request.max_new_tokens, request.batch_size)
    prefill_cache = estimate_kv_bytes(config, request.context_tokens, request.batch_size)
    ceiling = request.available_bytes
    if request.user_budget_bytes is not None:
        ceiling = min(ceiling, request.user_budget_bytes)
    usable = int(ceiling * (1-request.safety_margin))
    # Prefill is full context for query-agnostic eviction; compressed final size does not remove this peak.
    per_request_prefill = request.scratch_bytes + request.restore_pass_bytes + prefill_cache
    prefill_peak = int((request.model_bytes + per_request_prefill * live_requests) *
                       (1+request.safety_margin))
    if prefill_peak > usable:
        return Decision(False, False, None, False, True, False, prefill_peak, None,
                        "Full-context prefill peak exceeds the safe memory reservation")

    mode = request.policy
    target = max(0, (usable - request.model_bytes) // live_requests - request.scratch_bytes)
    ratios = RETENTION_RATIOS
    if mode == Policy.QUALITY:
        ratios = (1.0, 0.5, 0.4, 0.25, 0.2, 0.1, 0.05)
    elif mode == Policy.PERFORMANCE:
        ratios = (1.0, 0.5, 0.4, 0.25, 0.2, 0.1, 0.05)
    elif mode == Policy.MEMORY_SAVING:
        ratios = tuple(reversed(RETENTION_RATIOS))
    else:
        # Adaptive policy scales conservatism with pressure and observed latency.
        if request.latency_target_ms and request.historical_latency_ms and request.historical_latency_ms > request.latency_target_ms:
            ratios = (0.4, 0.25, 0.2, 0.1, 0.05, 0.5, 1.0)
        elif target < full_cache:
            ratios = (0.5, 0.4, 0.25, 0.2, 0.1, 0.05, 1.0)
    if not request.kvzip_supported:
        ratios = (1.0,)
    for ratio in ratios:
        final = int(full_cache * ratio)
        restore = mode == Policy.ADAPTIVE and request.restore_supported and ratio <= 0.25 and ratio < 1.0
        # Actual full prefill dominates safety; restore-pass overhead is already reserved above.
        if final <= target:
            return Decision(True, ratio < 1.0, ratio, restore, False, False, prefill_peak,
                            final, "Admitted; budget includes generated-token growth")
    reason = ("Physical KVzip compaction is unavailable and full cache does not fit"
              if not request.kvzip_supported else
              "No supported retention budget fits; request should be queued or rejected")
    return Decision(False, False, None, False, True, False, prefill_peak, None, reason)
