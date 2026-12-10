"""KV-cache sizing and inspection helpers, independent of a particular model library."""

from dataclasses import dataclass
from typing import Any, Iterable


@dataclass(frozen=True)
class CacheConfig:
    layers: int
    kv_heads: int
    head_dim: int
    bytes_per_element: int

    def __post_init__(self) -> None:
        if min(self.layers, self.kv_heads, self.head_dim, self.bytes_per_element) <= 0:
            raise ValueError("Cache dimensions and element size must be positive")


def config_from_hf(model_config: Any, bytes_per_element: int) -> CacheConfig:
    """Build a conservative uniform decoder cache config from a HF-style config."""
    layers = getattr(model_config, "num_hidden_layers", None)
    heads = getattr(model_config, "num_key_value_heads", None)
    if heads is None:
        heads = getattr(model_config, "num_attention_heads", None)
    hidden = getattr(model_config, "hidden_size", None)
    head_dim = getattr(model_config, "head_dim", None)
    if head_dim is None and hidden and getattr(model_config, "num_attention_heads", None):
        head_dim = hidden // model_config.num_attention_heads
    if not all((layers, heads, head_dim)):
        raise ValueError("Model config lacks decoder layer, KV-head, or head-dimension data")
    return CacheConfig(int(layers), int(heads), int(head_dim), int(bytes_per_element))


def estimate_kv_bytes(config: CacheConfig, tokens: int, batch_size: int = 1) -> int:
    """Logical bytes for a standard key/value cache; supports GQA via kv_heads."""
    if tokens < 0 or batch_size < 1:
        raise ValueError("tokens must be >= 0 and batch_size must be >= 1")
    return 2 * config.layers * config.kv_heads * config.head_dim * tokens * batch_size * config.bytes_per_element


def tensor_bytes(tensor: Any) -> int:
    """Return logical bytes represented by tensor elements (not allocator reservation)."""
    nbytes = getattr(tensor, "nbytes", None)
    if isinstance(nbytes, int):
        return nbytes
    numel = getattr(tensor, "numel", None)
    element_size = getattr(tensor, "element_size", None)
    if callable(numel) and callable(element_size):
        return int(numel()) * int(element_size())
    raise TypeError("Expected an array/tensor exposing nbytes or numel() and element_size()")


def tensor_storage_bytes(tensor: Any) -> int | None:
    """Return backing storage bytes when the tensor library exposes that measurement."""
    storage = getattr(tensor, "untyped_storage", None)
    if callable(storage):
        try:
            return int(storage().nbytes())
        except (AttributeError, RuntimeError, TypeError):
            return None
    return None


def inspect_legacy_cache(cache: Iterable[Any]) -> dict[str, Any]:
    """Inspect legacy HF tuple caches shaped as layer -> (key, value)."""
    layers = list(cache)
    shapes, dtypes, total, physical_total = [], set(), 0, 0
    physical_measurable = True
    lengths = set()
    for layer in layers:
        if not isinstance(layer, (tuple, list)) or len(layer) < 2:
            raise ValueError("Expected each cache layer to contain key and value tensors")
        for tensor in layer[:2]:
            shape = tuple(int(x) for x in tensor.shape)
            if len(shape) < 3:
                raise ValueError("Cache tensors must include batch, sequence, and feature dimensions")
            shapes.append(shape)
            lengths.add(shape[-2])
            dtypes.add(str(getattr(tensor, "dtype", "unknown")))
            total += tensor_bytes(tensor)
            storage_size = tensor_storage_bytes(tensor)
            if storage_size is None:
                physical_measurable = False
            else:
                physical_total += storage_size
    return {"layers": len(layers), "tensor_shapes": shapes, "dtypes": sorted(dtypes),
            "cached_tokens": max(lengths, default=0), "logical_bytes": total,
            "physical_bytes": physical_total if physical_measurable else None,
            "layout": "legacy tuple cache; physical_bytes is backing storage when exposed"}
