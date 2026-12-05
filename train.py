"""Train and track all configured math-score regression models."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Mapping

from src.config import load_pipeline_config
from src.pipeline.train_pipeline import TrainingPipeline
from src.tracking.mlflow_utils import MLflowTracker, load_environment


def _flatten_config(
    values: Mapping[str, Any],
    prefix: str = "",
) -> dict[str, Any]:
    flattened: dict[str, Any] = {}
    for key, value in values.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping):
            flattened.update(_flatten_config(value, name))
        else:
            flattened[name] = value
    return flattened


def _load_params(path: str | Path | None) -> dict[str, dict[str, Any]]:
    if path is None:
        return {}
    with Path(path).open("r", encoding="utf-8") as handle:
        values = json.load(handle)
    if "models" in values:
        return {
            name: dict(item.get("best_params", item))
            for name, item in values["models"].items()
        }
    if values.get("best_model") and "best_params" in values:
        return {values["best_model"]: dict(values["best_params"])}
    return {}


def _metric_key(model_name: str, split: str, metric_name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", model_name.lower()).strip("_")
    return f"models.{slug}.{split}.{metric_name}"


def _tracking_metrics(result: Mapping[str, Any]) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for model_name, splits in result["metrics"].items():
        for split, values in splits.items():
            for metric_name, value in values.items():
                metrics[_metric_key(model_name, split, metric_name)] = float(value)
    best_name = str(result["best_model"])
    for split, values in result["metrics"][best_name].items():
        for metric_name, value in values.items():
            metrics[f"best.{split}.{metric_name}"] = float(value)
    return metrics


def run_training(
    config_path: str | Path = "configs/train.yaml",
    params_file: str | Path | None = None,
) -> dict[str, Any]:
    load_environment()
    config = load_pipeline_config(config_path)
    effective_params_file = params_file
    if effective_params_file is None:
        saved_params = Path(config["tuning"]["best_params_path"])
        if saved_params.is_file():
            effective_params_file = saved_params
    params_by_model = _load_params(effective_params_file)
    tracker_config = config["mlflow"]
    tracker = MLflowTracker(
        enabled=bool(tracker_config["enabled"]),
        tracking_uri=tracker_config.get("tracking_uri"),
        local_tracking_uri=tracker_config.get("local_tracking_uri"),
        experiment_name=str(tracker_config["experiment_name"]),
        run_name=str(config["experiment_name"]),
    )

    try:
        tracker.start_run()
        params = _flatten_config(config)
        for model_name, model_params in params_by_model.items():
            for key, value in model_params.items():
                params[f"selected_params.{model_name}.{key}"] = value
        tracker.log_params(params)

        result = TrainingPipeline(config).run(params_by_model)
        metrics_path = Path(config["paths"]["training_metrics"])
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with metrics_path.open("w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)

        tracker.log_metrics(_tracking_metrics(result))
        tracker.log_artifact(result["model_path"], artifact_path="model")
        tracker.log_artifact(config["paths"]["preprocessor"], artifact_path="model")
        tracker.log_artifact(metrics_path, artifact_path="metrics")
        print(json.dumps(result, indent=2))
        return result
    finally:
        tracker.end_run()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the exam-score models.")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--params-file", default=None)
    args = parser.parse_args()
    run_training(args.config, params_file=args.params_file)


if __name__ == "__main__":
    main()
