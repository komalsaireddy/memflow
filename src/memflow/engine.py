"""Optional Transformers baseline. Compression is deliberately not approximated here."""


class TransformersEngine:
    def __init__(self, model_id: str, device: str = "auto", dtype: str = "auto"):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Install MemFlow with the 'inference' extra to run real model inference") from exc
        self.torch = torch
        self.model_id = model_id
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
        if device == "auto":
            if torch.cuda.is_available():
                target_device = "cuda"
            elif mps_backend is not None and mps_backend.is_available():
                target_device = "mps"
            else:
                target_device = "cpu"
        else:
            target_device = device
        if target_device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but no CUDA device is available")
        if target_device == "mps" and (mps_backend is None or not mps_backend.is_available()):
            raise RuntimeError("MPS was requested but this PyTorch build has no available MPS device")
        model_dtype = getattr(torch, dtype) if dtype not in ("auto", "") else "auto"
        if target_device == "mps" and model_dtype == "auto":
            model_dtype = torch.float16
        load_kwargs = {"torch_dtype": model_dtype}
        if target_device.startswith("cuda"):
            load_kwargs["device_map"] = "auto" if target_device == "cuda" else {"": target_device}
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
        if not target_device.startswith("cuda"):
            self.model.to(target_device)
        self.device = target_device
        self.model.eval()

    def generate(self, prompt: str, max_new_tokens: int = 128, **kwargs) -> dict:
        if max_new_tokens < 1 or max_new_tokens > 4096:
            raise ValueError("max_new_tokens must be in [1, 4096]")
        encoded = self.tokenizer(prompt, return_tensors="pt")
        device = next(self.model.parameters()).device
        encoded = {k: v.to(device) for k, v in encoded.items()}
        from .benchmarks import _preflight
        memory_plan = _preflight(self, int(encoded["input_ids"].shape[-1]), max_new_tokens)
        with self.torch.inference_mode():
            result = self.model.generate(**encoded, max_new_tokens=max_new_tokens,
                                         use_cache=True, **kwargs)
        prompt_length = encoded["input_ids"].shape[-1]
        output = result[0, prompt_length:]
        return {"text": self.tokenizer.decode(output, skip_special_tokens=True),
                "prompt_tokens": int(prompt_length), "generated_tokens": int(output.numel()),
                "model_id": self.model_id, "method": "full-cache baseline",
                "cache_optimization": "none", "memory_preflight": memory_plan}

    def stream_generate(self, prompt: str, max_new_tokens: int = 128,
                        cancellation_event=None, **kwargs):
        """Yield decoded chunks from actual autoregressive generation."""
        from threading import Event, Thread
        from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

        if max_new_tokens < 1 or max_new_tokens > 4096:
            raise ValueError("max_new_tokens must be in [1, 4096]")
        encoded = self.tokenizer(prompt, return_tensors="pt")
        device = next(self.model.parameters()).device
        encoded = {k: v.to(device) for k, v in encoded.items()}
        from .benchmarks import _preflight
        _preflight(self, int(encoded["input_ids"].shape[-1]), max_new_tokens)
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True,
                                        skip_special_tokens=True, timeout=5.0)
        cancelled = cancellation_event or Event()
        failures = []

        class StopOnDisconnect(StoppingCriteria):
            def __call__(self, input_ids, scores, **extra):
                return cancelled.is_set()

        def run_generation():
            try:
                with self.torch.inference_mode():
                    self.model.generate(**encoded, max_new_tokens=max_new_tokens,
                                        use_cache=True, streamer=streamer,
                                        stopping_criteria=StoppingCriteriaList([StopOnDisconnect()]),
                                        **kwargs)
            except BaseException as exc:
                failures.append(exc)
                streamer.on_finalized_text("", stream_end=True)

        worker = Thread(target=run_generation, daemon=True)
        worker.start()
        try:
            yield from streamer
        finally:
            cancelled.set()
            worker.join(timeout=1.0)
        if failures:
            raise RuntimeError(f"Generation failed: {failures[0]}") from failures[0]

    def answer_many(self, context: str, questions: list[str], method: str = "full_cache",
                    retention_ratio: float = 1.0, max_new_tokens: int = 128,
                    restorekv_plus: bool = False) -> dict:
        """Run upstream KVPress with one context prefill and multiple isolated questions."""
        if not questions or len(questions) > 32 or any(not q.strip() for q in questions):
            raise ValueError("Provide between 1 and 32 non-empty questions")
        try:
            from kvpress.pipeline import KVPressTextGenerationPipeline
            from transformers import DynamicCache
        except ImportError as exc:
            if method == "full_cache":
                return self._answer_many_full_cache_recompute(
                    context, questions, max_new_tokens
                )
            raise RuntimeError("Install the separate 'research-kvpress' extra for KV cache research") from exc
        from .research import make_kvpress
        press = make_kvpress(method, retention_ratio, self.model_id, restorekv_plus)
        pipeline = KVPressTextGenerationPipeline(model=self.model, tokenizer=self.tokenizer)
        context_tokens = len(self.tokenizer(context, add_special_tokens=False)["input_ids"])
        largest_question = max(len(self.tokenizer(q, add_special_tokens=False)["input_ids"]) for q in questions)
        from .benchmarks import _preflight
        memory_plan = _preflight(self, context_tokens + largest_question + 128,
                                 max_new_tokens, scratch_factor=1.0,
                                 minimum_scratch_bytes=1024 * 1024**2)
        cache = DynamicCache()
        import time
        started = time.perf_counter()
        result = pipeline(context=context, questions=questions, press=press,
                          max_new_tokens=max_new_tokens, cache=cache)
        elapsed = time.perf_counter() - started
        answers = result.get("answers", [])
        cache_bytes = 0
        cache_shapes = []
        for layer in getattr(cache, "layers", []):
            for tensor in (getattr(layer, "keys", None), getattr(layer, "values", None)):
                if tensor is not None:
                    cache_bytes += int(tensor.numel()) * int(tensor.element_size())
                    cache_shapes.append(tuple(int(n) for n in tensor.shape))
        from .cache import config_from_hf, estimate_kv_bytes
        model_config = config_from_hf(self.model.config, int(next(self.model.parameters()).element_size()))
        original_bytes = estimate_kv_bytes(model_config, context_tokens, 1)
        return {"answers": answers, "model_id": self.model_id, "method": method,
                "retention_ratio": retention_ratio, "compression_ratio": 1-retention_ratio,
                "queries_answered": len(answers), "context_tokens": context_tokens,
                "batch_end_to_end_seconds": elapsed,
                "original_logical_cache_bytes": original_bytes,
                "reference_cache_tensor_bytes": cache_bytes,
                "reference_cache_tensor_shapes": cache_shapes,
                "requested_logical_budget_bytes": int(original_bytes*retention_ratio),
                "memory_semantics": "KVPress reference path; tensor bytes are measured, requested budget is logical. "
                    "No physical reduction is claimed unless measured tensor storage confirms it.",
                "memory_preflight": memory_plan,
                "restorekv_adapter": getattr(press, "restore_model_name", None) if press else None}

    def _answer_many_full_cache_recompute(self, context: str, questions: list[str],
                                          max_new_tokens: int) -> dict:
        """Portable full-cache fallback when the optional KVPress package is absent."""
        import time
        from .cache import config_from_hf, estimate_kv_bytes

        context_tokens = len(self.tokenizer(context, add_special_tokens=False)["input_ids"])
        answers = []
        started = time.perf_counter()
        for question in questions:
            answer = self.generate(f"{context}\n\n{question}", max_new_tokens=max_new_tokens)
            answers.append(answer["text"])
        elapsed = time.perf_counter() - started
        parameter = next(self.model.parameters())
        config = config_from_hf(self.model.config, int(parameter.element_size()))
        logical_bytes = estimate_kv_bytes(config, context_tokens, 1)
        return {
            "answers": answers,
            "model_id": self.model_id,
            "method": "full_cache",
            "retention_ratio": 1.0,
            "compression_ratio": 0.0,
            "queries_answered": len(answers),
            "context_tokens": context_tokens,
            "batch_end_to_end_seconds": elapsed,
            "original_logical_cache_bytes": logical_bytes,
            "reference_cache_tensor_bytes": None,
            "reference_cache_tensor_shapes": [],
            "requested_logical_budget_bytes": logical_bytes,
            "memory_semantics": "Full-cache Transformers fallback. Each question re-prefills the context; "
                "no shared cache tensor or physical compression is reported.",
            "cache_reuse": "context prefilling repeated independently for each question",
            "memory_preflight": "checked separately before every question",
            "restorekv_adapter": None,
        }
