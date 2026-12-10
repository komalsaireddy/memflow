import unittest
import tempfile
import sys
import types
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

from memflow.cache import CacheConfig, config_from_hf, estimate_kv_bytes, inspect_legacy_cache
from memflow.controller import Policy, Workload, choose_configuration
from memflow.prediction import (LinearRegressor, PREDICTOR_FEATURES, analytical_peak,
                                load_reliable_memory_predictor, regression_metrics)
from memflow.simulation import Link, transfer_estimate
from memflow.store import BenchmarkStore
from memflow.scheduler import RequestScheduler
from memflow.research import eviction_ratio
from memflow.orchestration import plan_adaptive_cache


class FakeTensor:
    def __init__(self, shape, dtype="float16"):
        self.shape = shape
        self.dtype = dtype

    def numel(self):
        return __import__("math").prod(self.shape)

    def element_size(self):
        return 2


class FakeParameter:
    device = SimpleNamespace(type="cpu")

    def element_size(self):
        return 2


class FakeIds:
    def __init__(self, shape):
        self.shape = shape

    def to(self, _device):
        return self


class FakeGenerated:
    def __init__(self, count):
        self.count = count

    def numel(self):
        return self.count


class FakeOutput:
    def __init__(self, total_tokens, prompt_tokens):
        self.total_tokens = total_tokens
        self.prompt_tokens = prompt_tokens

    def __getitem__(self, key):
        if key == (0, slice(self.prompt_tokens, None)):
            return FakeGenerated(self.total_tokens - self.prompt_tokens)
        raise IndexError(key)


class FakeTorch:
    @staticmethod
    def inference_mode():
        return nullcontext()


class FakeTokenizer:
    def __call__(self, _prompt, return_tensors=None, add_special_tokens=True):
        if return_tensors:
            return {"input_ids": FakeIds((1, 5))}
        return {"input_ids": [1, 2, 3]}

    @staticmethod
    def decode(_tokens, skip_special_tokens=True):
        return "generated"


class FakeGenerativeModel:
    config = SimpleNamespace(num_hidden_layers=2, num_key_value_heads=2,
                             num_attention_heads=2, hidden_size=64,
                             max_position_embeddings=4096)

    def parameters(self):
        return iter([FakeParameter()])

    def forward(self, input_ids=None, past_key_values=None, **_kwargs):
        return SimpleNamespace(past_key_values=object())

    def generate(self, input_ids, max_new_tokens=128, use_cache=True, **_kwargs):
        self.forward(input_ids=input_ids, past_key_values=None)
        for _ in range(max(0, max_new_tokens - 1)):
            self.forward(input_ids=FakeIds((1, 1)), past_key_values=object())
        return FakeOutput(input_ids.shape[-1] + max_new_tokens, input_ids.shape[-1])


class CoreTests(unittest.TestCase):
    def test_gqa_cache_size_uses_kv_heads(self):
        self.assertEqual(estimate_kv_bytes(CacheConfig(32, 8, 128, 2), 100, 2), 26_214_400)

    def test_cache_config_rejects_nonpositive_dimensions(self):
        for invalid in (0, -1):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                CacheConfig(invalid, 8, 128, 2)

    def test_estimator_rejects_negative_tokens(self):
        with self.assertRaises(ValueError):
            estimate_kv_bytes(CacheConfig(2, 2, 32, 2), -1)

    def test_config_from_hf_supports_grouped_query_attention(self):
        model = SimpleNamespace(num_hidden_layers=32, num_key_value_heads=8,
                                num_attention_heads=32, hidden_size=4096)
        self.assertEqual(config_from_hf(model, 2), CacheConfig(32, 8, 128, 2))

    def test_inspection_reports_tensor_shapes_and_logical_bytes(self):
        fake = FakeTensor((1, 8, 100, 128))
        info = inspect_legacy_cache(((fake, fake),))
        self.assertEqual(info["layers"], 1)
        self.assertEqual(info["cached_tokens"], 100)
        self.assertEqual(info["logical_bytes"], 409_600)
        self.assertIsNone(info["physical_bytes"])

    def test_controller_rejects_when_full_prefill_does_not_fit(self):
        result = choose_configuration(CacheConfig(32, 8, 128, 2), Workload(
            8192, 512, available_bytes=10_000_000, model_bytes=2_000_000,
            policy=Policy.MEMORY_SAVING))
        self.assertFalse(result.admitted)
        self.assertTrue(result.queue)
        self.assertIn("prefill", result.reason)

    def test_controller_returns_supported_ratio_and_accounts_for_output(self):
        result = choose_configuration(CacheConfig(4, 2, 32, 2), Workload(
            100, 20, available_bytes=20_000_000, policy=Policy.ADAPTIVE))
        self.assertTrue(result.admitted)
        self.assertIn(result.retention_ratio, (0.05, 0.1, 0.2, 0.25, 0.4, 0.5, 1.0))
        self.assertIsNotNone(result.estimated_final_cache_bytes)

    def test_analytical_prediction_is_conservative(self):
        estimate = analytical_peak(100, 200, 50, 0.2)
        self.assertEqual(estimate.peak_bytes, 420)
        self.assertIn("analytical", estimate.source)

    def test_linear_regressor_trains_and_predicts(self):
        model = LinearRegressor().fit([[1], [2], [3]], [2, 4, 6])
        self.assertAlmostEqual(model.predict([4]), 8, delta=0.2)
        with self.assertRaisesRegex(ValueError, "finite numbers"):
            LinearRegressor().fit([[1], [float("nan")]], [1, 2])

    def test_predictor_artifact_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = f"{directory}/model.json"
            original = LinearRegressor().fit([[1], [2], [3]], [2, 4, 6])
            original.save(path)
            restored = LinearRegressor.load(path)
            self.assertAlmostEqual(restored.predict([4]), 8, delta=0.2)

    def test_unvalidated_predictor_falls_back_and_validated_predictor_loads(self):
        import json
        with tempfile.TemporaryDirectory() as directory:
            model_path = f"{directory}/model.json"
            report_path = f"{directory}/report.json"
            width = len(PREDICTOR_FEATURES)
            features = [[float((row + 1) * (column + 1))
                         for column in range(width)] for row in range(12)]
            model = LinearRegressor(epochs=100).fit(features, [float(i + 1) for i in range(12)])
            model.save(model_path)
            report = {"feature_columns": list(PREDICTOR_FEATURES), "validation": {
                "samples": 12, "ml": {"mae": 1.0, "rmse": 1.0},
                "analytical": {"mae": 2.0, "rmse": 2.0}}}
            with open(report_path, "w") as stream:
                json.dump(report, stream)
            loaded, state = load_reliable_memory_predictor(model_path, report_path)
            self.assertIsNotNone(loaded)
            self.assertEqual(state, "validated predictor")
            report["validation"]["ml"]["mae"] = 3.0
            with open(report_path, "w") as stream:
                json.dump(report, stream)
            loaded, state = load_reliable_memory_predictor(model_path, report_path)
            self.assertIsNone(loaded)
            self.assertEqual(state, "validation did not beat analytical baseline")
            report["validation"]["ml"]["mae"] = float("nan")
            with open(report_path, "w") as stream:
                json.dump(report, stream)
            loaded, state = load_reliable_memory_predictor(model_path, report_path)
            self.assertIsNone(loaded)
            self.assertEqual(state, "validation metrics are invalid")

    def test_regression_metrics(self):
        result = regression_metrics([1, 3], [2, 1])
        self.assertEqual(result["mae"], 1.5)
        self.assertAlmostEqual(result["rmse"], 2.5 ** 0.5)

    def test_simulator_labels_estimates_and_capacity(self):
        result = transfer_estimate(1000, Link(1000, 0.01, 500), 2)
        self.assertEqual(result["label"], "SIMULATED")
        self.assertAlmostEqual(result["estimated_seconds"], 2.01)
        self.assertFalse(result["fits_capacity"])

    def test_benchmark_store_persists_and_lists_results(self):
        with tempfile.TemporaryDirectory() as directory:
            store = BenchmarkStore(f"{directory}/results.sqlite3")
            result = {"benchmark_id": "run-1", "started_at": "2026-12-11T00:00:00Z",
                "model_id": "test/model", "method": "full-cache baseline", "status": "completed",
                "measured": True, "context_results": []}
            store.save_benchmark(result)
            self.assertEqual(store.get_benchmark("run-1"), result)
            self.assertEqual(store.list_benchmarks(), [result])

    def test_scheduler_admits_within_limit_and_releases_once(self):
        scheduler = RequestScheduler(1)
        lease = scheduler.try_reserve()
        self.assertIsNotNone(lease)
        self.assertIsNone(scheduler.try_reserve())
        lease.release()
        lease.release()
        second = scheduler.try_reserve()
        self.assertIsNotNone(second)
        self.assertEqual(scheduler.active_count, 1)
        second.release()
        self.assertEqual(scheduler.active_count, 0)

    def test_research_retention_maps_to_upstream_eviction_semantics(self):
        self.assertEqual(eviction_ratio(0.5), 0.5)
        self.assertEqual(eviction_ratio(0.05), 0.95)
        with self.assertRaises(ValueError):
            eviction_ratio(0.3)

    def test_pinned_kvpress_does_not_advertise_physical_compaction(self):
        from memflow.research import kvpress_physical_compaction_available
        self.assertFalse(kvpress_physical_compaction_available())

    def test_adaptive_plan_routes_by_memory_and_backend_support(self):
        config = CacheConfig(32, 32, 128, 2)
        plenty = plan_adaptive_cache(
            config, context_tokens=100, max_question_tokens=12, max_new_tokens=128,
            available_bytes=16 * 1024**3, restore_supported=True,
        )
        self.assertTrue(plenty.admitted)
        self.assertEqual(plenty.method, "full_cache")
        # RestoreKV's extra reserve does not fit, so the valid lower overhead
        # route is KVzip. The tighter prefill budget must reject.
        pressured = plan_adaptive_cache(
            config, context_tokens=100, max_question_tokens=12, max_new_tokens=4096,
            available_bytes=1_600_000_000, kvzip_supported=True, restore_supported=True,
        )
        self.assertTrue(pressured.admitted)
        self.assertEqual(pressured.method, "kvzip")
        self.assertEqual(pressured.retention_ratio, 0.1)
        self.assertIn("RestoreKV reserve did not fit", pressured.reason)
        restore_over_budget = plan_adaptive_cache(
            config, context_tokens=100, max_question_tokens=12, max_new_tokens=4096,
            available_bytes=1_500_000_000, kvzip_supported=True, restore_supported=True,
        )
        self.assertFalse(restore_over_budget.admitted)
        self.assertEqual(restore_over_budget.method, "reject")
        self.assertIn("Full-context prefill", restore_over_budget.reason)
        large_generation = dict(context_tokens=10_000, max_question_tokens=40,
                                max_new_tokens=100_000)
        supported = plan_adaptive_cache(
            CacheConfig(32, 8, 128, 2), **large_generation,
            available_bytes=9 * 1024**3, kvzip_supported=True, restore_supported=True,
        )
        self.assertEqual(supported.method, "restorekv")
        self.assertEqual(supported.retention_ratio, 0.25)
        fallback = plan_adaptive_cache(
            CacheConfig(32, 8, 128, 2), **large_generation,
            available_bytes=8 * 1024**3, kvzip_supported=True, restore_supported=True,
        )
        self.assertEqual(fallback.method, "kvzip")
        self.assertIn("RestoreKV reserve did not fit", fallback.reason)
        unavailable = plan_adaptive_cache(
            CacheConfig(32, 8, 128, 2), **large_generation,
            available_bytes=9 * 1024**3, kvzip_supported=True, restore_supported=False,
        )
        self.assertTrue(unavailable.admitted)
        self.assertEqual(unavailable.method, "kvzip")

    def test_adaptive_plan_rejects_when_prefill_headroom_is_insufficient(self):
        result = plan_adaptive_cache(
            CacheConfig(32, 8, 128, 2), context_tokens=8192, max_new_tokens=512,
            available_bytes=1 * 1024**3, restore_supported=True,
        )
        self.assertFalse(result.admitted)
        self.assertEqual(result.method, "reject")

    def test_adaptive_plan_accounts_for_question_tokens_and_concurrency(self):
        config = CacheConfig(32, 8, 128, 2)
        one = plan_adaptive_cache(
            config, context_tokens=1024, max_question_tokens=32, max_new_tokens=128,
            available_bytes=8 * 1024**3, restore_supported=False,
        )
        concurrent = plan_adaptive_cache(
            config, context_tokens=1024, max_question_tokens=512, max_new_tokens=128,
            available_bytes=8 * 1024**3, restore_supported=False, concurrent_requests=2,
        )
        self.assertEqual(one.estimated_prefill_tokens, 1056)
        self.assertEqual(concurrent.estimated_prefill_tokens, 1536)
        self.assertGreater(concurrent.estimated_prefill_peak_bytes,
                           one.estimated_prefill_peak_bytes)

    def test_adaptive_plan_uses_validated_peak_as_conservative_reserve(self):
        plan = plan_adaptive_cache(
            CacheConfig(32, 8, 128, 2), context_tokens=1024,
            max_question_tokens=64, max_new_tokens=256,
            available_bytes=8 * 1024**3, restore_supported=False,
            predicted_peak_bytes=6 * 1024**3,
        )
        self.assertEqual(plan.prediction_source, "validated ML + analytical floor")
        self.assertEqual(plan.predicted_peak_bytes, 6 * 1024**3)
        self.assertGreater(plan.estimated_prefill_peak_bytes,
                           plan.predicted_peak_bytes or 0)

    def test_adaptive_plan_never_selects_unavailable_compression_backend(self):
        config = CacheConfig(32, 32, 128, 2)
        fits = plan_adaptive_cache(
            config, context_tokens=100, max_question_tokens=12, max_new_tokens=128,
            available_bytes=16 * 1024**3, kvzip_supported=False,
            restore_supported=True,
        )
        self.assertTrue(fits.admitted)
        self.assertEqual(fits.method, "full_cache")
        cannot_compress = plan_adaptive_cache(
            config, context_tokens=100, max_question_tokens=12, max_new_tokens=4096,
            available_bytes=1_600_000_000, kvzip_supported=False,
            restore_supported=True,
        )
        self.assertFalse(cannot_compress.admitted)
        self.assertEqual(cannot_compress.method, "reject")
        self.assertIn("Physical KVzip compaction is unavailable", cannot_compress.reason)

    def test_adaptive_plan_defaults_to_no_unverified_physical_compaction(self):
        plan = plan_adaptive_cache(
            CacheConfig(32, 32, 128, 2), context_tokens=100,
            max_question_tokens=12, max_new_tokens=4096,
            available_bytes=1_600_000_000, restore_supported=True,
        )
        self.assertFalse(plan.admitted)
        self.assertEqual(plan.method, "reject")
        self.assertIn("Physical KVzip compaction is unavailable", plan.reason)

    def test_transformers_fallback_reprefills_each_question_without_kvpress(self):
        from memflow.engine import TransformersEngine
        engine = object.__new__(TransformersEngine)
        engine.model_id = "test/tiny"
        engine.tokenizer = FakeTokenizer()
        engine.model = SimpleNamespace(
            config=SimpleNamespace(num_hidden_layers=2, num_key_value_heads=2,
                                   num_attention_heads=2, hidden_size=64),
            parameters=lambda: iter([FakeParameter()]),
        )
        prompts = []
        engine.generate = lambda prompt, max_new_tokens=128: prompts.append(prompt) or {"text": "ok"}
        result = engine.answer_many("doc words", ["question one", "question two"],
                                    method="full_cache", max_new_tokens=8)
        self.assertEqual(result["answers"], ["ok", "ok"])
        self.assertEqual(len(prompts), 2)
        self.assertIn("re-prefills", result["memory_semantics"])
        self.assertEqual(result["reference_cache_tensor_bytes"], None)

    def test_answer_many_hands_one_context_and_question_batch_to_kvpress(self):
        from memflow.engine import TransformersEngine

        class DynamicCache:
            layers = []

        class FakePipeline:
            calls = []

            def __init__(self, model, tokenizer):
                self.model, self.tokenizer = model, tokenizer

            def __call__(self, inputs, **kwargs):
                call = {"inputs": inputs, **kwargs}
                self.calls.append(call)
                tensor = FakeTensor((1, 2, 3, 32))
                call["cache"].layers = [SimpleNamespace(keys=tensor, values=tensor)]
                return {"answers": ["a1", "a2"]}

        fake_kvpress = types.ModuleType("kvpress")
        fake_kvpress.__path__ = []
        pipeline_module = types.ModuleType("kvpress.pipeline")
        pipeline_module.KVPressTextGenerationPipeline = FakePipeline
        fake_transformers = types.ModuleType("transformers")
        fake_transformers.DynamicCache = DynamicCache
        engine = object.__new__(TransformersEngine)
        engine.model_id = "test/tiny"
        engine.tokenizer = FakeTokenizer()
        engine.model = FakeGenerativeModel()
        FakePipeline.calls.clear()
        press = object()
        with patch.dict(sys.modules, {"kvpress": fake_kvpress,
                                     "kvpress.pipeline": pipeline_module,
                                     "transformers": fake_transformers}), \
             patch("memflow.research.make_kvpress", return_value=press), \
             patch("memflow.benchmarks._preflight", wraps=__import__("memflow.benchmarks", fromlist=["_preflight"])._preflight) as preflight, \
             patch("memflow.benchmarks._available_memory_bytes", return_value=4 * 1024**3):
            result = engine.answer_many("shared context", ["first question", "second question"],
                                        method="kvzip", retention_ratio=0.5,
                                        max_new_tokens=8)
        self.assertEqual(result["answers"], ["a1", "a2"])
        self.assertEqual(result["queries_answered"], 2)
        self.assertEqual(len(FakePipeline.calls), 1)
        self.assertEqual(FakePipeline.calls[0]["inputs"], "shared context")
        self.assertEqual(FakePipeline.calls[0]["questions"], ["first question", "second question"])
        self.assertIs(FakePipeline.calls[0]["press"], press)
        self.assertEqual(result["reference_cache_tensor_bytes"], 2 * 1 * 2 * 3 * 32 * 2)
        self.assertEqual(preflight.call_args.kwargs["retention_ratio"], 1.0)
        self.assertIn("full physical cache", result["memory_semantics"])

    def test_profile_generate_separates_prefill_and_decode_forward_time(self):
        from memflow.engine import TransformersEngine
        engine = object.__new__(TransformersEngine)
        engine.model_id = "test/tiny"
        engine.torch = FakeTorch()
        engine.tokenizer = FakeTokenizer()
        engine.model = FakeGenerativeModel()
        with patch("memflow.benchmarks._available_memory_bytes", return_value=4 * 1024**3):
            result = engine.profile_generate("small prompt", max_new_tokens=4, do_sample=False)
        self.assertEqual(result["text"], "generated")
        self.assertEqual(result["prompt_tokens"], 5)
        self.assertEqual(result["generated_tokens"], 4)
        self.assertGreaterEqual(result["prefill_forward_seconds"], 0)
        self.assertGreaterEqual(result["decode_forward_seconds"], 0)
        self.assertEqual(result["decode_steps_measured"], 3)
        self.assertEqual(result["forward_calls"], 4)

    def test_research_preflight_checks_full_prefill_and_retained_decode_cache(self):
        from memflow.benchmarks import _preflight
        engine = SimpleNamespace(model=FakeGenerativeModel())
        with patch("memflow.benchmarks._available_memory_bytes", return_value=1_000_000):
            with self.assertRaisesRegex(MemoryError, "Estimated inference peak"):
                _preflight(engine, 1000, 2048, scratch_factor=0,
                           minimum_scratch_bytes=0, safety_margin=0)
            compressed = _preflight(engine, 1000, 2048, scratch_factor=0,
                                    minimum_scratch_bytes=0, retention_ratio=0.25,
                                    safety_margin=0)
        self.assertLess(compressed["estimated_prefill_peak_bytes"], 1_000_000)
        self.assertLess(compressed["estimated_decode_peak_bytes"], 1_000_000)
        self.assertEqual(compressed["retained_decode_cache_bytes"],
                         int(compressed["estimated_kv_bytes"] * 0.25))


if __name__ == "__main__":
    unittest.main()
