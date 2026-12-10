"""Train and evaluate the optional memory regression model from measured CSVs."""

import argparse
import csv
import json
from pathlib import Path

from memflow.prediction import LinearRegressor, regression_metrics

FEATURES = ("context_tokens", "requested_output_tokens", "cache_retention_ratio",
            "batch_size", "bytes_per_element", "model_parameter_bytes")
TARGET = "measured_peak_bytes"


def read_dataset(path: Path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"No measurement rows found in {path}")
    required = set(FEATURES) | {TARGET, "analytical_peak_bytes"}
    if not required.issubset(rows[0]):
        raise ValueError(f"{path} must have columns: {', '.join(sorted(required))}")
    features = [[float(row[key]) for key in FEATURES] for row in rows]
    measured = [float(row[TARGET]) for row in rows]
    analytical = [float(row["analytical_peak_bytes"]) for row in rows]
    return features, measured, analytical


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--model-out", type=Path, required=True)
    parser.add_argument("--report-out", type=Path, required=True)
    args = parser.parse_args()
    train_x, train_y, _ = read_dataset(args.train)
    model = LinearRegressor().fit(train_x, train_y)
    report = {"feature_columns": list(FEATURES), "target": TARGET,
              "split_files": {"train": str(args.train), "validation": str(args.validation), "test": str(args.test)},
              "data_provenance": "Caller-supplied measurements; MemFlow ships no synthetic measurement data."}
    for name, path in (("validation", args.validation), ("test", args.test)):
        values, measured, analytical = read_dataset(path)
        predicted = [model.predict(row) for row in values]
        report[name] = {"ml": regression_metrics(measured, predicted),
                        "analytical": regression_metrics(measured, analytical),
                        "samples": len(measured)}
    model.save(args.model_out)
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
