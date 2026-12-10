"""Translate a memory-controller decision into a concrete cache backend plan."""

from dataclasses import asdict, dataclass

from .cache import CacheConfig, estimate_kv_bytes
from .controller import Policy, Workload, choose_configuration


@dataclass(frozen=True)
class AdaptivePlan:
    admitted: bool
    method: str
    retention_ratio: float | None
    estimated_prefill_peak_bytes: int
    estimated_final_cache_bytes: int | None
    estimated_prefill_tokens: int
    available_bytes: int
    predicted_peak_bytes: int | None
    prediction_source: str
    reason: str

    def as_dict(self) -> dict:
        return asdict(self)


def plan_adaptive_cache(
    config: CacheConfig,
    *,
    context_tokens: int,
    max_question_tokens: int = 0,
    max_new_tokens: int,
    available_bytes: int,
    kvzip_supported: bool = False,
    restore_supported: bool,
    predicted_peak_bytes: int | None = None,
    user_budget_bytes: int | None = None,
    safety_margin: float = 0.15,
    concurrent_requests: int = 1,
) -> AdaptivePlan:
    """Choose a real route only after full-context prefill passes admission control.

    Scratch and RestoreKV overhead are conservative analytical reserves, not measured
    allocations. Runtime results must still report tensor and device measurements.
    """
    if available_bytes < 0:
        raise ValueError("available_bytes must be non-negative")
    if context_tokens < 1 or max_question_tokens < 0:
        raise ValueError("context_tokens must be positive and max_question_tokens non-negative")
    if concurrent_requests < 1:
        raise ValueError("concurrent_requests must be positive")
    if predicted_peak_bytes is not None and predicted_peak_bytes < 0:
        raise ValueError("predicted_peak_bytes must be non-negative")
    prefill_tokens = context_tokens + max_question_tokens
    prefill_cache_bytes = estimate_kv_bytes(config, prefill_tokens)
    # Match the full-cache generation preflight: reserve 25% of the
    # generation-sized KV estimate, with a 1 GiB minimum.
    runtime_cache_bytes = estimate_kv_bytes(config, prefill_tokens + max_new_tokens, 1)
    scratch_reserve = max(1024 * 1024**2, int(runtime_cache_bytes * 0.25))
    if predicted_peak_bytes is not None:
        predicted_extra = max(
            0, (predicted_peak_bytes - prefill_cache_bytes * concurrent_requests)
            // concurrent_requests,
        )
        scratch_reserve = max(scratch_reserve, predicted_extra)
    # RestoreKV performs an additional research pass. Its peak is not measured
    # locally, so reserve a 1 GiB floor or 10% of the generation-sized KV estimate.
    restore_reserve = max(512 * 1024**2, int(runtime_cache_bytes * 0.10))

    def decide(can_restore: bool):
        return choose_configuration(config, Workload(
            context_tokens=prefill_tokens,
            max_new_tokens=max_new_tokens,
            concurrent_requests=concurrent_requests,
            scratch_bytes=scratch_reserve,
            # First choose against the ordinary prefill path. RestoreKV's extra
            # pass is checked separately so its reserve cannot suppress KVzip.
            restore_pass_bytes=0,
            available_bytes=available_bytes,
            user_budget_bytes=user_budget_bytes,
            safety_margin=safety_margin,
            policy=Policy.ADAPTIVE,
            kvzip_supported=kvzip_supported,
            restore_supported=can_restore and kvzip_supported,
        ))

    decision = decide(restore_supported)
    restore_peak_bytes = int((prefill_cache_bytes + scratch_reserve + restore_reserve)
                             * concurrent_requests * (1 + safety_margin))
    safe_ceiling = min(available_bytes, user_budget_bytes) if user_budget_bytes else available_bytes
    safe_available = int(safe_ceiling * (1 - safety_margin))
    restore_fallback = False
    if decision.admitted and decision.use_restore and restore_peak_bytes > safe_available:
        decision = decide(False)
        restore_fallback = True
    ratio = decision.retention_ratio
    if not decision.admitted:
        method = "reject"
    elif ratio == 1.0:
        method = "full_cache"
    elif decision.use_restore:
        method = "restorekv"
    else:
        method = "kvzip"
    reason = decision.reason
    estimated_peak = decision.estimated_prefill_peak_bytes
    if method == "restorekv":
        estimated_peak = max(estimated_peak, restore_peak_bytes)
    elif restore_fallback:
        reason += "; RestoreKV reserve did not fit, selected KVzip instead"
    return AdaptivePlan(
        admitted=decision.admitted,
        method=method,
        retention_ratio=ratio,
        estimated_prefill_peak_bytes=estimated_peak,
        estimated_final_cache_bytes=decision.estimated_final_cache_bytes,
        estimated_prefill_tokens=prefill_tokens,
        available_bytes=available_bytes,
        predicted_peak_bytes=predicted_peak_bytes,
        prediction_source="validated ML + analytical floor" if predicted_peak_bytes is not None else "analytical",
        reason=reason,
    )
