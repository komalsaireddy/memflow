"""HTTP-level checks that run in CI with the API extra installed."""

import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

try:
    from fastapi.testclient import TestClient
    from memflow import api
    from memflow.scheduler import RequestScheduler
    from memflow.store import BenchmarkStore
except (ImportError, RuntimeError) as exc:  # optional dependencies in local core-only env
    raise unittest.SkipTest(f"API integration dependencies unavailable: {exc}") from exc


class ApiIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.previous_store = api._store
        self.previous_engine = api.engine
        self.previous_scheduler = api.scheduler
        self.previous_contexts = dict(api.contexts)
        api._store = BenchmarkStore(Path(self.temp_dir.name) / "api-tests.sqlite3")
        api.engine = None
        api.scheduler = RequestScheduler(1)
        api.contexts.clear()
        self.client = TestClient(api.app)

    def tearDown(self):
        self.client.close()
        api._store = self.previous_store
        api.engine = self.previous_engine
        api.scheduler = self.previous_scheduler
        api.contexts.clear()
        api.contexts.update(self.previous_contexts)
        self.temp_dir.cleanup()

    def test_health_models_and_request_id(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ok")
        self.assertTrue(response.headers.get("x-request-id"))
        self.assertEqual(self.client.get("/api/v1/models").json()["loaded"], [])

    def test_context_ownership_cache_inspection_and_cleanup(self):
        created = self.client.post("/api/v1/contexts", json={
            "text": "private context", "owner": "alice"})
        self.assertEqual(created.status_code, 201)
        context_id = created.json()["context_id"]

        denied = self.client.get(f"/api/v1/cache/{context_id}", params={"owner": "bob"})
        self.assertEqual(denied.status_code, 403)
        cache = self.client.get(f"/api/v1/cache/{context_id}", params={"owner": "alice"})
        self.assertEqual(cache.status_code, 200)
        self.assertIsNone(cache.json()["cache"])

        deleted = self.client.delete(f"/api/v1/contexts/{context_id}", params={"owner": "alice"})
        self.assertEqual(deleted.status_code, 200)
        self.assertEqual(deleted.json()["deleted"], True)
        missing = self.client.get(f"/api/v1/cache/{context_id}", params={"owner": "alice"})
        self.assertEqual(missing.status_code, 404)

    def test_context_input_validation(self):
        response = self.client.post("/api/v1/contexts", json={"text": "", "owner": "alice"})
        self.assertEqual(response.status_code, 422)

    def test_analytical_memory_and_simulation_endpoints(self):
        estimate = self.client.post("/api/v1/predict-memory", json={
            "layers": 2, "kv_heads": 2, "head_dim": 32,
            "tokens": 100, "bytes_per_element": 2})
        self.assertEqual(estimate.status_code, 200)
        self.assertEqual(estimate.json()["estimated_kv_bytes"], 51_200)
        self.assertFalse(estimate.json()["measured"])

        simulation = self.client.post("/api/v1/simulate", json={
            "bandwidth_bytes_per_second": 1000, "latency_seconds": 0.01,
            "capacity_bytes": 2000, "bytes_moved": 1000})
        self.assertEqual(simulation.status_code, 200)
        self.assertEqual(simulation.json()["label"], "SIMULATED")

    def test_invalid_memory_estimate_returns_structured_error(self):
        response = self.client.post("/api/v1/predict-memory", json={"layers": 0})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["detail"]["code"], "invalid_estimate_input")

    def test_generation_requires_explicit_model_load(self):
        response = self.client.post("/api/v1/generate", json={"prompt": "hello"})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["detail"]["code"], "model_not_loaded")

    def test_experiment_list_starts_empty(self):
        response = self.client.get("/api/v1/experiments")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["experiments"], [])

    def test_adaptive_query_applies_prefill_safe_route_to_engine(self):
        class FakeParameter:
            device = SimpleNamespace(type="cpu")

            def element_size(self):
                return 2

        class FakeTokenizer:
            def __call__(self, text, add_special_tokens=False):
                return {"input_ids": text.split()}

        class FakeModel:
            config = SimpleNamespace(num_hidden_layers=32, num_key_value_heads=32,
                                     num_attention_heads=32, hidden_size=4096)

            def parameters(self):
                return iter([FakeParameter()])

        class FakeEngine:
            model_id = "Qwen/Qwen3-8B"
            model = FakeModel()
            tokenizer = FakeTokenizer()
            received = None

            def answer_many(self, context, questions, method, retention_ratio,
                            max_new_tokens, restorekv_plus, safety_margin):
                self.received = (method, retention_ratio, max_new_tokens, safety_margin)
                return {"answers": ["answer" for _ in questions], "queries_answered": len(questions),
                        "method": method, "retention_ratio": retention_ratio,
                        "context_tokens": 1, "original_logical_cache_bytes": 100,
                        "reference_cache_tensor_bytes": 80,
                        "requested_logical_budget_bytes": 25, "memory_semantics": "test"}

        api.engine = FakeEngine()
        created = self.client.post("/api/v1/contexts", json={
            "text": "shared context", "owner": "alice"})
        context_id = created.json()["context_id"]
        with patch("memflow.benchmarks._available_memory_bytes", return_value=1_600_000_000), \
             patch("memflow.api.kvzip_available", return_value=True), \
             patch("memflow.api.restorekv_available", return_value=True), \
             patch("memflow.api.kvpress_physical_compaction_available", return_value=True), \
             patch.dict("os.environ", {"MEMFLOW_PREDICTOR_PATH": "",
                                       "MEMFLOW_PREDICTOR_REPORT": ""}):
            response = self.client.post("/api/v1/cache/optimise", json={
                "context_id": context_id, "owner": "alice", "questions": ["question"],
                "method": "adaptive", "max_new_tokens": 4096})
        self.assertEqual(response.status_code, 200, response.text)
        payload = response.json()
        self.assertEqual(payload["method"], "kvzip")
        self.assertEqual(payload["adaptive_decision"]["method"], "kvzip")
        self.assertEqual(api.engine.received, ("kvzip", 0.1, 4096, 0.15))
        self.assertEqual(payload["adaptive_decision"]["prediction_source"], "analytical")

        with patch("memflow.benchmarks._available_memory_bytes", return_value=1_600_000_000), \
             patch("memflow.api.kvzip_available", return_value=True), \
             patch("memflow.api.restorekv_available", return_value=True), \
             patch("memflow.api.kvpress_physical_compaction_available", return_value=False):
            no_compaction = self.client.post("/api/v1/cache/optimise", json={
                "context_id": context_id, "owner": "alice", "questions": ["question"],
                "method": "adaptive", "max_new_tokens": 4096})
        self.assertEqual(no_compaction.status_code, 507)
        self.assertIn("Physical KVzip compaction is unavailable",
                      no_compaction.json()["detail"]["message"])

        large_context = self.client.post("/api/v1/contexts", json={
            "text": "token " * 30_000, "owner": "alice"})
        self.assertEqual(large_context.status_code, 201)
        with patch("memflow.benchmarks._available_memory_bytes", return_value=1_600_000_000), \
             patch("memflow.api.kvzip_available", return_value=True), \
             patch("memflow.api.restorekv_available", return_value=True):
            rejected = self.client.post("/api/v1/cache/optimise", json={
                "context_id": large_context.json()["context_id"], "owner": "alice",
                "questions": ["question"], "method": "adaptive", "max_new_tokens": 4096})
        self.assertEqual(rejected.status_code, 507)
        self.assertEqual(rejected.json()["detail"]["code"], "insufficient_memory")
        self.assertEqual(api.engine.received, ("kvzip", 0.1, 4096, 0.15))
        self.assertEqual(api.scheduler.active_count, 0)


if __name__ == "__main__":
    unittest.main()
