"""Small online linear predictor with conservative analytical fallback."""

from dataclasses import dataclass
import json
from math import isfinite, sqrt
from pathlib import Path
from typing import Sequence


PREDICTOR_FEATURES = (
    "context_tokens", "requested_output_tokens", "cache_retention_ratio",
    "batch_size", "bytes_per_element", "model_parameter_bytes",
    "model_layers", "kv_heads", "head_dim", "concurrent_requests",
    "available_memory_bytes", "device_cpu", "device_cuda", "device_mps",
)


@dataclass(frozen=True)
class MemoryEstimate:
    peak_bytes: int
    source: str


class LinearRegressor:
    """A dependency-free SGD linear model; train only from recorded measurements."""
    def __init__(self, learning_rate: float = 0.05, epochs: int = 1200):
        self.learning_rate, self.epochs = learning_rate, epochs
        self.weights: list[float] | None = None
        self.feature_means: list[float] | None = None
        self.feature_scales: list[float] | None = None
        self.target_mean = 0.0
        self.target_scale = 1.0

    def fit(self, features: Sequence[Sequence[float]], targets: Sequence[float]) -> "LinearRegressor":
        if not features or len(features) != len(targets):
            raise ValueError("Training features and targets must be non-empty and aligned")
        width = len(features[0])
        if width == 0 or any(len(row) != width for row in features):
            raise ValueError("Feature rows must have equal, nonzero width")
        try:
            finite_values = all(isfinite(float(value)) for row in features for value in row)
            finite_targets = all(isfinite(float(value)) for value in targets)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Training features and targets must be finite numbers") from exc
        if not finite_values or not finite_targets:
            raise ValueError("Training features and targets must be finite numbers")
        means = [sum(row[i] for row in features)/len(features) for i in range(width)]
        scales = []
        for i, mean in enumerate(means):
            variance = sum((row[i]-mean)**2 for row in features)/len(features)
            scales.append(sqrt(variance) or 1.0)
        target_mean = sum(targets)/len(targets)
        target_variance = sum((y-target_mean)**2 for y in targets)/len(targets)
        target_scale = sqrt(target_variance) or 1.0
        normalized = [[(x-m)/s for x, m, s in zip(row, means, scales)] for row in features]
        normalized_targets = [(y-target_mean)/target_scale for y in targets]
        weights = [0.0] * (width + 1)
        for _ in range(self.epochs):
            grad = [0.0] * len(weights)
            for row, target in zip(normalized, normalized_targets):
                error = weights[0] + sum(w*x for w, x in zip(weights[1:], row)) - target
                grad[0] += error
                for i, x in enumerate(row, 1):
                    grad[i] += error*x
            scale = self.learning_rate / len(features)
            weights = [w - scale*g for w, g in zip(weights, grad)]
        if not all(isfinite(value) for value in weights):
            raise ValueError("Training diverged to non-finite model weights")
        self.weights = weights
        self.feature_means, self.feature_scales = means, scales
        self.target_mean, self.target_scale = target_mean, target_scale
        return self

    def predict(self, features: Sequence[float]) -> float:
        if self.weights is None:
            raise RuntimeError("Predictor has not been trained")
        if len(features) + 1 != len(self.weights):
            raise ValueError("Feature width differs from trained model")
        if not all(isfinite(float(value)) for value in features):
            raise ValueError("Prediction features must be finite numbers")
        if self.feature_means is None or self.feature_scales is None:
            raise RuntimeError("Predictor normalization state is missing")
        normalized = [(x-m)/s for x, m, s in zip(features, self.feature_means, self.feature_scales)]
        predicted = self.weights[0] + sum(w*x for w, x in zip(self.weights[1:], normalized))
        return self.target_mean + predicted*self.target_scale

    def save(self, path: str | Path) -> None:
        if self.weights is None or self.feature_means is None or self.feature_scales is None:
            raise RuntimeError("Train the predictor before saving it")
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps({"format_version": 1, "weights": self.weights,
            "feature_means": self.feature_means, "feature_scales": self.feature_scales,
            "target_mean": self.target_mean, "target_scale": self.target_scale}, indent=2) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> "LinearRegressor":
        data = json.loads(Path(path).read_text())
        if data.get("format_version") != 1:
            raise ValueError("Unsupported predictor artifact format")
        model = cls()
        model.weights = [float(x) for x in data["weights"]]
        model.feature_means = [float(x) for x in data["feature_means"]]
        model.feature_scales = [float(x) for x in data["feature_scales"]]
        model.target_mean = float(data["target_mean"])
        model.target_scale = float(data["target_scale"])
        if len(model.weights) != len(model.feature_means) + 1 or len(model.feature_means) != len(model.feature_scales):
            raise ValueError("Predictor artifact has inconsistent dimensions")
        numeric_state = (model.weights + model.feature_means + model.feature_scales
                         + [model.target_mean, model.target_scale])
        if not all(isfinite(value) for value in numeric_state):
            raise ValueError("Predictor artifact contains non-finite values")
        if any(scale <= 0 for scale in model.feature_scales) or model.target_scale <= 0:
            raise ValueError("Predictor artifact contains invalid normalization scales")
        return model


def regression_metrics(actual: Sequence[float], predicted: Sequence[float]) -> dict[str, float]:
    if not actual or len(actual) != len(predicted):
        raise ValueError("Actual and predicted values must be non-empty and aligned")
    if not all(isfinite(float(value)) for value in [*actual, *predicted]):
        raise ValueError("Metric inputs must be finite numbers")
    errors = [a-p for a, p in zip(actual, predicted)]
    return {"mae": sum(abs(e) for e in errors)/len(errors),
            "rmse": sqrt(sum(e*e for e in errors)/len(errors)),
            "max_abs_error": max(abs(e) for e in errors)}


def load_reliable_memory_predictor(model_path: str | Path,
                                   report_path: str | Path,
                                   minimum_validation_samples: int = 10
                                   ) -> tuple[LinearRegressor | None, str]:
    """Load only a predictor with the expected schema and held-out validation gain."""
    try:
        report = json.loads(Path(report_path).read_text())
        if tuple(report.get("feature_columns", ())) != PREDICTOR_FEATURES:
            return None, "feature schema mismatch"
        validation = report["validation"]
        if int(validation["samples"]) < minimum_validation_samples:
            return None, "too few validation samples"
        learned = validation["ml"]
        analytical = validation["analytical"]
        learned_errors = [float(learned[key]) for key in ("mae", "rmse")]
        analytical_errors = [float(analytical[key]) for key in ("mae", "rmse")]
        if (not all(isfinite(value) and value >= 0
                    for value in learned_errors + analytical_errors)):
            return None, "validation metrics are invalid"
        if (learned_errors[0] > analytical_errors[0]
                or learned_errors[1] > analytical_errors[1]):
            return None, "validation did not beat analytical baseline"
        model = LinearRegressor.load(model_path)
        if model.weights is None or len(model.weights) != len(PREDICTOR_FEATURES) + 1:
            return None, "model feature width mismatch"
        return model, "validated predictor"
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None, "predictor artifact or validation report is invalid"


def analytical_peak(cache_bytes: int, model_bytes: int, scratch_bytes: int,
                    allocator_margin: float = 0.15) -> MemoryEstimate:
    if min(cache_bytes, model_bytes, scratch_bytes) < 0 or allocator_margin < 0:
        raise ValueError("Memory inputs and margin must be non-negative")
    subtotal = cache_bytes + model_bytes + scratch_bytes
    return MemoryEstimate(int(subtotal * (1 + allocator_margin)), "conservative analytical estimate")
