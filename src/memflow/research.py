"""Thin adapters to NVIDIA KVPress's upstream KVzip and RestoreKV implementations."""

SUPPORTED_RESTOREKV_KVPRESS_MODELS = {
    "Qwen3-8B", "Llama-3.1-8B-Instruct",
}
SUPPORTED_RETENTION_RATIOS = (1.0, 0.5, 0.4, 0.25, 0.2, 0.1, 0.05)


def kvpress_physical_compaction_available() -> bool:
    """Whether the pinned KVPress reference presses free K/V tensor storage.

    KVPress 0.5.5 records evicted positions as attention masks; its DynamicCache
    tensors remain allocated. Treat compaction as unavailable for memory routing
    until a backend demonstrates smaller live tensors.
    """
    return False


def kvzip_available() -> bool:
    """Return whether the pipeline and KVzip imports needed by inference work."""
    from importlib import import_module
    try:
        import_module("kvpress.pipeline")
        import_module("kvpress.presses.kvzip_press")
        transformers = import_module("transformers")
        return hasattr(transformers, "DynamicCache")
    except (ImportError, RuntimeError, OSError):
        return False


def restorekv_available() -> bool:
    """Return whether the upstream RestoreKV press can be imported."""
    if not kvzip_available():
        return False
    from importlib import import_module
    try:
        module = import_module("kvpress.presses.restorekv_press")
        return hasattr(module, "RestoreKVPress")
    except (ImportError, RuntimeError, OSError):
        return False


def eviction_ratio(retention_ratio: float) -> float:
    if retention_ratio not in SUPPORTED_RETENTION_RATIOS:
        raise ValueError(f"Retention must be one of {SUPPORTED_RETENTION_RATIOS}")
    return 1.0 - retention_ratio


def make_kvpress(method: str, retention_ratio: float, model_id: str, plus: bool = False):
    """Instantiate upstream presses; compression_ratio is the fraction evicted."""
    ratio = eviction_ratio(retention_ratio)
    if method not in ("full_cache", "kvzip", "restorekv"):
        raise ValueError("method must be full_cache, kvzip, or restorekv")
    if method == "full_cache" or retention_ratio == 1.0:
        return None
    try:
        from kvpress.presses.kvzip_press import KVzipPress
        from kvpress.presses.restorekv_press import RestoreKVPress
    except ImportError as exc:
        raise RuntimeError("Install the separate 'research-kvpress' extra to use real KVzip/RestoreKV") from exc
    compression_ratio = ratio
    if method == "kvzip":
        return KVzipPress(compression_ratio=compression_ratio)
    base_model_name = model_id.rstrip("/").split("/")[-1]
    if base_model_name not in SUPPORTED_RESTOREKV_KVPRESS_MODELS:
        raise ValueError("The KVPress RestoreKV adapter is documented only for Qwen3-8B and "
                         "Llama-3.1-8B-Instruct; standalone .pt checkpoints use a separate evaluator.")
    return RestoreKVPress(compression_ratio=compression_ratio,
                          kvzip_plus_normalization=plus)
