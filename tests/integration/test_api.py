"""HTTP-level checks that run in CI with the API extra installed."""

import tempfile
import unittest
from pathlib import Path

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
        self.assertEqual(estimate.json()["estimated_kv_bytes"], 102_400)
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


if __name__ == "__main__":
    unittest.main()
