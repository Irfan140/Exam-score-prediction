"""Optuna objective for one configured tabular regressor trial."""

from __future__ import annotations

import re
from typing import Any, Mapping

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score

from src.components.model_trainer import create_model
from src.tracking.mlflow_utils import MLflowTracker


def _suggest_params(trial: Any, search_space: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    params: dict[str, Any] = {}
    for name, specification in search_space.items():
        kind = specification["type"]
        if kind == "float":
            params[name] = trial.suggest_float(
                name,
                float(specification["low"]),
                float(specification["high"]),
                log=bool(specification.get("log", False)),
                step=specification.get("step"),
            )
        elif kind == "int":
            params[name] = trial.suggest_int(
                name,
                int(specification["low"]),
                int(specification["high"]),
                step=int(specification.get("step", 1)),
                log=bool(specification.get("log", False)),
            )
        elif kind == "categorical":
            params[name] = trial.suggest_categorical(
                name, list(specification["choices"])
            )
        else:
            raise ValueError(f"Unsupported Optuna search-space type {kind!r} for {name}.")
    return params


def _metric_values(actual, predictions) -> dict[str, float]:
    return {
        "r2": float(r2_score(actual, predictions)),
        "rmse": float(mean_squared_error(actual, predictions) ** 0.5),
        "mae": float(mean_absolute_error(actual, predictions)),
    }


def objective(
    trial: Any,
    config: Mapping[str, Any],
    model_name: str,
    train_array,
    test_array,
) -> float:
    """Fit one trial, log its metrics and return its held-out test R²."""
    x_train, y_train = train_array[:, :-1], train_array[:, -1]
    x_test, y_test = test_array[:, :-1], test_array[:, -1]
    model_config = config["model"]
    model_specification = model_config["models"][model_name]
    params = _suggest_params(trial, model_specification.get("search_space", {}))
    model = create_model(model_name, model_config, params=params)
    cv_folds = int(config["tuning"]["cv_folds"])
    tracker_config = config["mlflow"]
    model_slug = re.sub(r"[^a-z0-9]+", "-", model_name.lower()).strip("-")
    tracker = MLflowTracker(
        enabled=bool(tracker_config["enabled"]),
        tracking_uri=tracker_config.get("tracking_uri"),
        local_tracking_uri=tracker_config.get("local_tracking_uri"),
        experiment_name=str(tracker_config["tuning_experiment_name"]),
        run_name=f"{model_slug}-trial-{trial.number}",
    )
    with tracker:
        tracker.log_params(
            {
                "trial": trial.number,
                "model": model_name,
                "cv_folds": cv_folds,
                "seed": config["seed"],
                **params,
            }
        )
        cv_scores = cross_val_score(
            model,
            x_train,
            y_train,
            cv=cv_folds,
            scoring="r2",
            error_score="raise",
        )
        model.fit(x_train, y_train)
        train_metrics = _metric_values(y_train, model.predict(x_train))
        test_metrics = _metric_values(y_test, model.predict(x_test))
        cv_mean_r2 = float(cv_scores.mean())
        trial.set_user_attr("cv_mean_r2", cv_mean_r2)
        trial.set_user_attr("test_metrics", test_metrics)
        metrics = {"cv.mean_r2": cv_mean_r2}
        metrics.update({f"train.{key}": value for key, value in train_metrics.items()})
        metrics.update({f"test.{key}": value for key, value in test_metrics.items()})
        tracker.log_metrics(metrics)
    return test_metrics["r2"]
