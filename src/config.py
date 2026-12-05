"""Load the YAML configuration used by training and evaluation entry points."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle) or {}
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping in {path}.")
    return value


def _is_kaggle() -> bool:
    return bool(os.getenv("KAGGLE_KERNEL_RUN_TYPE") or os.getenv("KAGGLE_URL_BASE"))


def _output_path(value: str | Path, *, kaggle: bool) -> str:
    path = Path(value).expanduser()
    if path.is_absolute():
        return str(path)
    root = Path("/kaggle/working") if kaggle else PROJECT_ROOT
    return str(root / path)


def load_pipeline_config(config_path: str | Path = "configs/train.yaml") -> dict[str, Any]:
    """Read train, data and model YAML and resolve runtime output locations."""
    path = Path(config_path).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path = path.resolve()
    config = _read_yaml(path)
    config["config_path"] = str(path)
    config["project_root"] = str(PROJECT_ROOT)

    data_config_path = Path(config["data_config"])
    if not data_config_path.is_absolute():
        data_config_path = PROJECT_ROOT / data_config_path
    data = _read_yaml(data_config_path.resolve())
    source_path = Path(data["source_path"]).expanduser()
    if not source_path.is_absolute():
        source_path = PROJECT_ROOT / source_path
    data["source_path"] = str(source_path.resolve())
    kaggle = _is_kaggle()
    data["output_paths"] = {
        key: _output_path(value, kaggle=kaggle)
        for key, value in data.get("output_paths", {}).items()
    }

    model_config_path = Path(config["model_config"])
    if not model_config_path.is_absolute():
        model_config_path = PROJECT_ROOT / model_config_path
    model = _read_yaml(model_config_path.resolve())

    config["data"] = data
    config["model"] = model
    config["paths"] = {
        key: _output_path(value, kaggle=kaggle)
        for key, value in config.get("paths", {}).items()
    }
    config["tuning"] = dict(config.get("tuning", {}))
    for key in ("journal_path", "best_params_path"):
        if key in config["tuning"]:
            config["tuning"][key] = _output_path(
                config["tuning"][key], kaggle=kaggle
            )
    config["mlflow"] = dict(config.get("mlflow", {}))
    if config["mlflow"].get("local_tracking_uri"):
        config["mlflow"]["local_tracking_uri"] = _output_path(
            config["mlflow"]["local_tracking_uri"], kaggle=kaggle
        )
    return config
