"""Run KVPress KVzip on a tiny random CPU model without downloading weights."""

from __future__ import annotations

import importlib.util
import json
import shlex
import sys
import tempfile
import types
from pathlib import Path


# KVPress 0.5.5 depends on fire 0.6.0, which imports `pipes`; Python 3.13+
# removed that stdlib module. Keep the compatibility alias local to this smoke
# process so it never changes MemFlow's runtime behavior.
if importlib.util.find_spec("pipes") is None:
    pipes = types.ModuleType("pipes")
    pipes.quote = shlex.quote
    sys.modules["pipes"] = pipes

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from memflow.engine import TransformersEngine


def main() -> None:
    vocab = {
        "[UNK]": 0, "[BOS]": 1, "[EOS]": 2, "context": 3, "alpha": 4,
        "beta": 5, "question": 6, "one": 7, "two": 8, "answer": 9,
        "the": 10, "is": 11, "short": 12, "text": 13,
    }
    tokenizer_model = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tokenizer_model.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer_model,
        unk_token="[UNK]",
        bos_token="[BOS]",
        eos_token="[EOS]",
        model_max_length=256,
    )

    with tempfile.TemporaryDirectory(prefix="memflow-kvpress-smoke-") as tokenizer_dir:
        tokenizer.save_pretrained(tokenizer_dir)
        config = LlamaConfig(
            vocab_size=len(vocab),
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
            name_or_path=tokenizer_dir,
        )
        torch.manual_seed(7)
        model = LlamaForCausalLM(config).eval()

        engine = object.__new__(TransformersEngine)
        engine.torch = torch
        engine.model_id = "tiny-random-llama"
        engine.tokenizer = tokenizer
        engine.model = model
        engine.device = "cpu"

        result = engine.answer_many(
            "context alpha beta short text",
            ["question one", "question two"],
            method="kvzip",
            retention_ratio=0.5,
            max_new_tokens=2,
            safety_margin=0.0,
        )

    memory = result["memory_preflight"]
    assert result["queries_answered"] == 2, result
    assert result["reference_cache_tensor_bytes"] > 0, result
    assert memory["retained_decode_cache_bytes"] == memory["estimated_kv_bytes"], memory
    assert "full physical cache" in result["memory_semantics"], result
    print(json.dumps({
        "model": "random two-layer Llama (CPU)",
        "queries_answered": result["queries_answered"],
        "logical_retention_target": result["retention_ratio"],
        "physical_cache_tensor_bytes": result["reference_cache_tensor_bytes"],
        "preflight_uses_full_cache": True,
        "quality_validated": False,
    }, indent=2))


if __name__ == "__main__":
    main()
