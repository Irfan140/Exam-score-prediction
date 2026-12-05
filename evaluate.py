"""Evaluate the configured model on the reproducible held-out test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.components.data_ingestion import DataIngestion
from src.config import load_pipeline_config
from src.tracking.mlflow_utils import load_environment
from src.utils import load_object


def run_evaluation(config_path: str | Path = "configs/train.yaml") -> dict[str, float | int | str]:
    load_environment()
    config = load_pipeline_config(config_path)
    _, test_path = DataIngestion(config["data"]).initiate_data_ingestion()
    test_data = pd.read_csv(test_path)
    target_column = config["data"]["target_column"]
    x_test = test_data.drop(columns=[target_column])
    y_test = test_data[target_column].to_numpy()

    model = load_object(config["paths"]["model"])
    preprocessor = load_object(config["paths"]["preprocessor"])
    transformed_test = preprocessor.transform(x_test)
    if hasattr(transformed_test, "toarray"):
        transformed_test = transformed_test.toarray()
    predictions = model.predict(transformed_test)
    metrics: dict[str, float | int | str] = {
        "model": type(model).__name__,
        "test_rows": int(len(y_test)),
        "r2": float(r2_score(y_test, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "mae": float(mean_absolute_error(y_test, predictions)),
    }

    metrics_path = Path(config["paths"]["evaluation_metrics"])
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    print(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the math-score model.")
    parser.add_argument("--config", default="configs/train.yaml")
    args = parser.parse_args()
    run_evaluation(args.config)


if __name__ == "__main__":
    main()
