"""Local-first API. Model weights are loaded only on an explicit model load request."""

from __future__ import annotations
import uuid
import time
import os
import math
from threading import Event
from typing import Literal
from .hardware import discover_hardware
from .scheduler import RequestScheduler
from .orchestration import plan_adaptive_cache
from .cache import config_from_hf
from .research import (SUPPORTED_RESTOREKV_KVPRESS_MODELS, kvpress_physical_compaction_available,
                       kvzip_available, restorekv_available)

try:
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import StreamingResponse
    from pydantic import BaseModel, Field
except ImportError as exc:  # pragma: no cover - depends on optional API extra
    raise RuntimeError("Install MemFlow with the 'api' extra to run the HTTP service") from exc

app = FastAPI(title="MemFlow AI", version="0.1.0")
contexts: dict[str, dict] = {}
engine = None
MAX_CONTEXTS = 128
MAX_CONTEXT_CHARS = 64_000_000
CONTEXT_TTL_SECONDS = 1800


class ContextInput(BaseModel):
    text: str = Field(min_length=1, max_length=1_000_000)
    owner: str = Field(min_length=1, max_length=128)


class ModelInput(BaseModel):
    model_id: str = Field(min_length=1, max_length=256)
    device: Literal["auto", "cpu", "mps", "cuda"] = "auto"


class GenerateInput(BaseModel):
    prompt: str = Field(min_length=1, max_length=100_000)
    max_new_tokens: int = Field(default=128, ge=1, le=4096)
    context_id: str | None = None
    owner: str | None = None
    method: Literal["full_cache", "kvzip", "restorekv"] = "full_cache"
    retention_ratio: float = Field(
        default=1.0, ge=0.05, le=1.0,
        description="Logical KV retention target; KVPress 0.5.5 does not free masked tensor storage.",
    )
    restorekv_plus: bool = False


class MultiQuestionInput(BaseModel):
    questions: list[str] = Field(min_length=1, max_length=32)
    method: Literal["adaptive", "kvzip", "restorekv"] = "adaptive"
    retention_ratio: float = Field(
        default=0.25, ge=0.05, le=1.0,
        description="Logical KV retention target; it is not a physical memory guarantee.",
    )
    max_new_tokens: int = Field(default=128, ge=1, le=4096)
    restorekv_plus: bool = False
    memory_budget_bytes: int | None = Field(default=None, gt=0)
    safety_margin: float = Field(default=0.15, ge=0.0, lt=1.0)


class OptimizeInput(MultiQuestionInput):
    context_id: str
    owner: str


class BenchmarkInput(BaseModel):
    context_lengths: list[int] = Field(default_factory=lambda: [512, 1024, 2048], min_length=1, max_length=12)
    repeats: int = Field(default=3, ge=1, le=20)
    max_new_tokens: int = Field(default=48, ge=1, le=256)


_store = None
active_requests = 0
active_cancellations: dict[str, Event] = {}
scheduler = RequestScheduler(int(os.environ.get("MEMFLOW_MAX_CONCURRENT_REQUESTS", "1")))


def benchmark_store():
    global _store
    if _store is None:
        from .store import BenchmarkStore
        _store = BenchmarkStore()
    return _store


def load_memory_predictor():
    model_path = os.environ.get("MEMFLOW_PREDICTOR_PATH")
    report_path = os.environ.get("MEMFLOW_PREDICTOR_REPORT")
    if not model_path or not report_path:
        return None, "not configured; analytical fallback"
    from .prediction import load_reliable_memory_predictor
    predictor, state = load_reliable_memory_predictor(model_path, report_path)
    return predictor, state


@app.middleware("http")
async def request_tracking(request, call_next):
    global active_requests
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id
    active_requests += 1
    try:
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response
    finally:
        active_requests -= 1


def expire_contexts() -> None:
    now = time.monotonic()
    expired = [key for key, value in contexts.items() if value["expires_monotonic"] <= now]
    for key in expired:
        del contexts[key]


@app.get("/health")
def health():
    kvzip_ready = kvzip_available()
    restorekv_ready = restorekv_available()
    _, predictor_state = load_memory_predictor()
    return {"status": "ok", "model_loaded": engine is not None,
            "memory_predictor": predictor_state,
            "compression_methods": {
                "kvzip": "pipeline imports available; model call not verified" if kvzip_ready else "install compatible research-kvpress extra",
                "restorekv": "press imports available; model call not verified" if restorekv_ready else "RestoreKV press unavailable"}}


@app.get("/api/v1/models")
def models():
    return {"loaded": [engine.model_id] if engine else [],
            "supported_restorekv": ["Qwen3-8B", "Llama-3.1-8B-Instruct"]}


@app.get("/api/v1/hardware")
def hardware():
    return discover_hardware()


@app.get("/api/v1/metrics")
def metrics():
    saved = benchmark_store().list_benchmarks()
    return {"active_contexts": len(contexts), "active_requests": active_requests,
            "benchmark_count": len(saved), "model_loaded": engine is not None}


@app.post("/api/v1/models/load")
def load_model(request: ModelInput):
    global engine
    from .engine import TransformersEngine
    try:
        engine = TransformersEngine(request.model_id, device=request.device)
    except Exception as exc:
        raise HTTPException(status_code=400, detail={"code": "model_load_failed", "message": str(exc)}) from exc
    return {"loaded": engine.model_id}


@app.post("/api/v1/contexts", status_code=201)
def create_context(request: ContextInput):
    expire_contexts()
    if len(contexts) >= MAX_CONTEXTS or sum(len(v["text"]) for v in contexts.values()) + len(request.text) > MAX_CONTEXT_CHARS:
        raise HTTPException(429, detail={"code": "context_capacity_reached", "message": "Delete or wait for an existing context to expire."})
    context_id = str(uuid.uuid4())
    contexts[context_id] = {"text": request.text, "owner": request.owner,
                             "expires_monotonic": time.monotonic() + CONTEXT_TTL_SECONDS}
    return {"context_id": context_id, "characters": len(request.text),
            "expires_in_seconds": CONTEXT_TTL_SECONDS}


@app.delete("/api/v1/contexts/{context_id}")
def delete_context(context_id: str, owner: str):
    expire_contexts()
    item = contexts.get(context_id)
    if item is None:
        raise HTTPException(404, detail={"code": "context_not_found"})
    if item["owner"] != owner:
        raise HTTPException(403, detail={"code": "context_owner_mismatch"})
    del contexts[context_id]
    return {"deleted": True}


@app.get("/api/v1/cache/{context_id}")
def cache_info(context_id: str, owner: str):
    expire_contexts()
    item = contexts.get(context_id)
    if item is None:
        raise HTTPException(404, detail={"code": "context_not_found"})
    if item["owner"] != owner:
        raise HTTPException(403, detail={"code": "context_owner_mismatch"})
    return {"context_id": context_id, "cache": None,
            "last_construction_stats": item.get("last_cache_stats"),
            "note": "Compressed tensors are scoped to a multi-question call and are not persisted."}


@app.post("/api/v1/generate")
def generate(request: GenerateInput):
    expire_contexts()
    if request.context_id:
        item = contexts.get(request.context_id)
        if item is None or item["owner"] != request.owner:
            raise HTTPException(404, detail={"code": "context_not_found"})
        context = item["text"]
        prompt = context + "\n\n" + request.prompt
    else:
        context = ""
        prompt = request.prompt
    if engine is None:
        raise HTTPException(503, detail={"code": "model_not_loaded", "message": "Load a model first."})
    reservation = scheduler.try_reserve()
    if reservation is None:
        raise HTTPException(429, detail={"code": "inference_capacity_reached", "message": "Request was not admitted; retry later."})
    try:
        if request.method != "full_cache":
            if not context:
                raise HTTPException(422, detail={"code": "context_required", "message": "KVzip/RestoreKV need a shared context."})
            return engine.answer_many(context, [request.prompt], method=request.method,
                                      retention_ratio=request.retention_ratio,
                                      max_new_tokens=request.max_new_tokens,
                                      restorekv_plus=request.restorekv_plus)
        return engine.generate(prompt, max_new_tokens=request.max_new_tokens)
    except HTTPException:
        raise
    except MemoryError as exc:
        raise HTTPException(507, detail={"code": "insufficient_memory", "message": str(exc)}) from exc
    except ValueError as exc:
        raise HTTPException(422, detail={"code": "invalid_generation_request", "message": str(exc)}) from exc
    except RuntimeError as exc:
        status = 503 if request.method != "full_cache" else 400
        code = "research_backend_unavailable" if request.method != "full_cache" else "generation_failed"
        raise HTTPException(status, detail={"code": code, "message": str(exc)}) from exc
    finally:
        reservation.release()


@app.post("/api/v1/generate/stream")
def generate_stream(request: GenerateInput, http_request: Request):
    expire_contexts()
    if request.context_id:
        item = contexts.get(request.context_id)
        if item is None or item["owner"] != request.owner:
            raise HTTPException(404, detail={"code": "context_not_found"})
        prompt = item["text"] + "\n\n" + request.prompt
    else:
        prompt = request.prompt
    if engine is None:
        raise HTTPException(503, detail={"code": "model_not_loaded", "message": "Load a model first."})
    if request.method != "full_cache":
        raise HTTPException(501, detail={"code": "research_streaming_unavailable",
            "message": "Streaming is available for the full-cache Transformers engine; KVPress research calls are batched."})
    reservation = scheduler.try_reserve()
    if reservation is None:
        raise HTTPException(429, detail={"code": "inference_capacity_reached", "message": "Request was not admitted; retry later."})
    request_id = http_request.state.request_id
    cancel_event = Event()
    active_cancellations[request_id] = cancel_event

    def events():
        import json
        try:
            for chunk in engine.stream_generate(prompt, max_new_tokens=request.max_new_tokens,
                                                cancellation_event=cancel_event):
                yield "data: " + json.dumps({"text": chunk}) + "\n\n"
            yield "data: [DONE]\n\n"
        except Exception as exc:
            yield "event: error\ndata: " + json.dumps({"code": "generation_failed", "message": str(exc)}) + "\n\n"
        finally:
            active_cancellations.pop(request_id, None)
            reservation.release()
    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/v1/contexts/{context_id}/ask")
def ask_context(context_id: str, request: MultiQuestionInput, owner: str):
    return answer_context(OptimizeInput(**{**request.model_dump(), "context_id": context_id, "owner": owner}))


def answer_context(request: OptimizeInput):
    expire_contexts()
    item = contexts.get(request.context_id)
    if item is None:
        raise HTTPException(404, detail={"code": "context_not_found"})
    if item["owner"] != request.owner:
        raise HTTPException(403, detail={"code": "context_owner_mismatch"})
    if engine is None:
        raise HTTPException(503, detail={"code": "model_not_loaded", "message": "Load a model first."})
    reservation = scheduler.try_reserve()
    if reservation is None:
        raise HTTPException(429, detail={"code": "inference_capacity_reached", "message": "Request was not admitted; retry later."})
    try:
        method = request.method
        retention_ratio = request.retention_ratio
        adaptive_decision = None
        if method == "adaptive":
            from .benchmarks import _available_memory_bytes
            available = _available_memory_bytes(engine)
            if available is None:
                raise MemoryError("Cannot determine available memory for adaptive admission")
            context_tokens = len(engine.tokenizer(item["text"], add_special_tokens=False)["input_ids"])
            max_question_tokens = 128 + max(
                len(engine.tokenizer(question, add_special_tokens=False)["input_ids"])
                for question in request.questions
            )
            parameter = next(engine.model.parameters())
            cache_config = config_from_hf(engine.model.config, int(parameter.element_size()))
            model_name = engine.model_id.rstrip("/").split("/")[-1]
            kvzip_ready = kvzip_available()
            restorekv_ready = restorekv_available()
            physical_compaction_ready = kvpress_physical_compaction_available()
            predictor, predictor_state = load_memory_predictor()
            predicted_peak_bytes = None
            parameters = list(engine.model.parameters()) if predictor is not None else []
            device_ids = {str(value.device) for value in parameters}
            if predictor is not None and len(device_ids) == 1:
                model_parameter_bytes = sum(int(value.numel()) * int(value.element_size())
                                            for value in parameters)
                device_type = str(parameter.device.type)
                memory_ceiling = min(available, request.memory_budget_bytes) if request.memory_budget_bytes else available
                features_by_name = {
                    "context_tokens": context_tokens + max_question_tokens,
                    "requested_output_tokens": request.max_new_tokens,
                    "cache_retention_ratio": 1.0,
                    "batch_size": 1,
                    "bytes_per_element": int(parameter.element_size()),
                    "model_parameter_bytes": model_parameter_bytes,
                    "model_layers": cache_config.layers,
                    "kv_heads": cache_config.kv_heads,
                    "head_dim": cache_config.head_dim,
                    "concurrent_requests": scheduler.active_count,
                    "available_memory_bytes": memory_ceiling,
                    "device_cpu": int(device_type == "cpu"),
                    "device_cuda": int(device_type == "cuda"),
                    "device_mps": int(device_type == "mps"),
                }
                from .prediction import PREDICTOR_FEATURES
                prediction = predictor.predict([features_by_name[name] for name in PREDICTOR_FEATURES])
                if math.isfinite(prediction) and prediction > 0:
                    predicted_peak_bytes = math.ceil(prediction)
                else:
                    predictor_state = "invalid prediction; analytical fallback"
            elif predictor is not None:
                predictor_state = "multi-device model; analytical fallback"
            adaptive_plan = plan_adaptive_cache(
                cache_config,
                context_tokens=context_tokens,
                max_question_tokens=max_question_tokens,
                max_new_tokens=request.max_new_tokens,
                available_bytes=available,
                kvzip_supported=(kvzip_ready and physical_compaction_ready),
                restore_supported=(kvzip_ready and restorekv_ready and physical_compaction_ready
                                   and model_name in SUPPORTED_RESTOREKV_KVPRESS_MODELS),
                predicted_peak_bytes=predicted_peak_bytes,
                user_budget_bytes=request.memory_budget_bytes,
                safety_margin=request.safety_margin,
                concurrent_requests=scheduler.active_count,
            )
            adaptive_decision = adaptive_plan.as_dict()
            adaptive_decision["memory_predictor"] = predictor_state
            adaptive_decision["kvpress_physical_compaction"] = physical_compaction_ready
            if not adaptive_plan.admitted:
                raise MemoryError(adaptive_plan.reason)
            method = adaptive_plan.method
            retention_ratio = adaptive_plan.retention_ratio
        result = engine.answer_many(item["text"], request.questions, method,
                                    retention_ratio, request.max_new_tokens,
                                    request.restorekv_plus, request.safety_margin)
        item["last_cache_stats"] = {key: result[key] for key in (
            "retention_ratio", "context_tokens", "original_logical_cache_bytes",
            "reference_cache_tensor_bytes", "requested_logical_budget_bytes", "memory_semantics")}
        result["context_id"] = request.context_id
        if adaptive_decision is not None:
            result["adaptive_decision"] = adaptive_decision
        result.setdefault("cache_reuse", "one context prefill shared by the supplied questions in this call")
        return result
    except MemoryError as exc:
        raise HTTPException(507, detail={"code": "insufficient_memory", "message": str(exc)}) from exc
    except ValueError as exc:
        raise HTTPException(422, detail={"code": "invalid_research_request", "message": str(exc)}) from exc
    except RuntimeError as exc:
        raise HTTPException(503, detail={"code": "research_backend_unavailable", "message": str(exc)}) from exc
    finally:
        reservation.release()


@app.post("/api/v1/requests/{request_id}/cancel")
def cancel_request(request_id: str):
    event = active_cancellations.get(request_id)
    if event is None:
        raise HTTPException(404, detail={"code": "request_not_cancellable", "request_id": request_id})
    event.set()
    return {"request_id": request_id, "cancellation_requested": True}


@app.post("/api/v1/chat/completions")
def chat(request: GenerateInput):
    return generate(request)


@app.post("/api/v1/cache/optimise")
def optimise(request: OptimizeInput):
    return answer_context(request)


@app.post("/api/v1/predict-memory")
def predict_memory(payload: dict):
    from .cache import CacheConfig, estimate_kv_bytes
    try:
        conf = CacheConfig(int(payload["layers"]), int(payload["kv_heads"]),
                           int(payload["head_dim"]), int(payload.get("bytes_per_element", 2)))
        size = estimate_kv_bytes(conf, int(payload["tokens"]), int(payload.get("batch_size", 1)))
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(422, detail={"code": "invalid_estimate_input", "message": str(exc)}) from exc
    return {"estimated_kv_bytes": size, "source": "analytical", "measured": False}


@app.post("/api/v1/simulate")
def simulate(payload: dict):
    from .simulation import Link, transfer_estimate
    try:
        link = Link(float(payload["bandwidth_bytes_per_second"]),
                    float(payload["latency_seconds"]), int(payload["capacity_bytes"]))
        return transfer_estimate(int(payload["bytes_moved"]), link,
                                 int(payload.get("concurrent_transfers", 1)))
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(422, detail={"code": "invalid_simulation_input", "message": str(exc)}) from exc


@app.post("/api/v1/benchmarks")
def start_benchmark(request: BenchmarkInput):
    if engine is None:
        raise HTTPException(503, detail={"code": "model_not_loaded", "message": "Load a model first."})
    reservation = scheduler.try_reserve()
    if reservation is None:
        raise HTTPException(429, detail={"code": "inference_capacity_reached", "message": "Request was not admitted; retry later."})
    try:
        from .benchmarks import run_retrieval_benchmark
        result = run_retrieval_benchmark(engine, request.context_lengths,
                                         request.repeats, request.max_new_tokens)
        benchmark_store().save_benchmark(result)
        return result
    except MemoryError as exc:
        raise HTTPException(507, detail={"code": "insufficient_memory", "message": str(exc)}) from exc
    except ValueError as exc:
        raise HTTPException(422, detail={"code": "invalid_benchmark_request", "message": str(exc)}) from exc
    except RuntimeError as exc:
        raise HTTPException(503, detail={"code": "benchmark_backend_unavailable", "message": str(exc)}) from exc
    finally:
        reservation.release()


@app.get("/api/v1/benchmarks/{benchmark_id}")
def benchmark_status(benchmark_id: str):
    result = benchmark_store().get_benchmark(benchmark_id)
    if result is None:
        raise HTTPException(404, detail={"code": "benchmark_not_found", "benchmark_id": benchmark_id})
    return result


@app.get("/api/v1/experiments")
def experiments():
    return {"experiments": benchmark_store().list_benchmarks()}
