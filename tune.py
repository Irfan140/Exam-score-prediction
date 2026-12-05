"""Tune every configured regressor with Optuna, then train the best models."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import optuna
from optuna.samplers import TPESampler
from optuna.storages.journal import JournalFileBackend

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.config import load_pipeline_config
from src.tracking.mlflow_utils import load_environment
from src.tuning.objective import objective


def _create_storage(journal_path: Path) -> optuna.storages.JournalStorage:
    journal_path.parent.mkdir(parents=True, exist_ok=True)
    return optuna.storages.JournalStorage(JournalFileBackend(str(journal_path)))


def _model_slug(model_name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", model_name.lower()).strip("-")


def _find_resume_study(
    storage: optuna.storages.JournalStorage,
    prefix: str,
) -> str:
    summaries = optuna.study.get_all_study_summaries(storage=storage)
    matches = [
        summary
        for summary in summaries
        if summary.study_name.startswith(f"{prefix}-")
    ]
    if not matches:
        raise ValueError(
            f"No Optuna study matching {prefix!r} was found in the shared journal."
        )
    matches.sort(
        key=lambda summary: summary.datetime_start.timestamp()
        if summary.datetime_start is not None
        else 0,
        reverse=True,
    )
    return matches[0].study_name


def _fail_interrupted_trials(study: optuna.Study) -> int:
    interrupted = [
        trial.number
        for trial in study.get_trials(deepcopy=False)
        if trial.state == optuna.trial.TrialState.RUNNING
    ]
    for trial_number in interrupted:
        study.tell(trial_number, state=optuna.trial.TrialState.FAIL)
    return len(interrupted)


def _load_training_arrays(config: dict[str, Any]):
    train_path, test_path = DataIngestion(config["data"]).initiate_data_ingestion()
    train_array, test_array, _ = DataTransformation(
        config["data"], config["paths"]["preprocessor"]
    ).initiate_data_transformation(train_path, test_path)
    return train_array, test_array


def _run_final_training(config_path: Path, best_params_path: Path) -> None:
    project_root = config_path.parent.parent
    command = [
        sys.executable,
        str(project_root / "train.py"),
        "--config",
        str(config_path),
        "--params-file",
        str(best_params_path),
    ]
    subprocess.run(command, cwd=project_root, check=True)


def _study_for_model(
    *,
    storage: optuna.storages.JournalStorage,
    model_prefix: str,
    n_trials: int,
    seed: int,
    resume: bool,
) -> tuple[optuna.Study, str, int]:
    if resume:
        study_name = _find_resume_study(storage, model_prefix)
    else:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        study_name = f"{model_prefix}-{timestamp}-{uuid.uuid4().hex[:6]}"
        optuna.create_study(
            study_name=study_name,
            storage=storage,
            sampler=TPESampler(seed=seed),
            direction="maximize",
        )
    study = optuna.load_study(
        study_name=study_name,
        storage=storage,
        sampler=TPESampler(seed=seed),
    )
    if resume:
        interrupted = _fail_interrupted_trials(study)
        if interrupted:
            print(f"Marked {interrupted} interrupted trial(s) as failed.", flush=True)
    completed = sum(
        trial.state == optuna.trial.TrialState.COMPLETE
        for trial in study.get_trials(deepcopy=False)
    )
    remaining = max(0, n_trials - completed)
    return study, study_name, remaining


def run_tuning(
    config_path: str | Path = "configs/train.yaml",
    n_trials: int | None = None,
    resume: bool = False,
    skip_final_training: bool = False,
) -> dict[str, Any]:
    load_environment()
    resolved_config_path = Path(config_path).expanduser()
    if not resolved_config_path.is_absolute():
        resolved_config_path = Path(__file__).resolve().parent / resolved_config_path
    resolved_config_path = resolved_config_path.resolve()
    config = load_pipeline_config(resolved_config_path)
    tuning_config = config["tuning"]
    target_trials = int(n_trials if n_trials is not None else tuning_config["n_trials"])
    if target_trials < 1:
        raise ValueError("--n-trials must be at least 1.")

    train_array, test_array = _load_training_arrays(config)
    journal_path = Path(tuning_config["journal_path"])
    storage = _create_storage(journal_path)
    summaries: dict[str, Any] = {}
    study_base = str(tuning_config["study_name"])
    seed = int(config["seed"])

    for model_index, model_name in enumerate(config["model"]["models"]):
        model_prefix = f"{study_base}-{_model_slug(model_name)}"
        study, study_name, remaining = _study_for_model(
            storage=storage,
            model_prefix=model_prefix,
            n_trials=target_trials,
            seed=seed + model_index,
            resume=resume,
        )
        completed_before = sum(
            trial.state == optuna.trial.TrialState.COMPLETE
            for trial in study.get_trials(deepcopy=False)
        )
        print(
            f"Optuna study {study_name}: {completed_before}/{target_trials} "
            f"completed; journal: {journal_path}.",
            flush=True,
        )
        if remaining:
            study.optimize(
                lambda trial, name=model_name: objective(
                    trial, config, name, train_array, test_array
                ),
                n_trials=remaining,
                timeout=tuning_config.get("timeout_seconds"),
                gc_after_trial=True,
            )

        study = optuna.load_study(study_name=study_name, storage=storage)
        complete_trials = [
            trial
            for trial in study.get_trials(deepcopy=False)
            if trial.state == optuna.trial.TrialState.COMPLETE
        ]
        if not complete_trials:
            raise RuntimeError(f"No Optuna trial completed for {model_name}.")
        best_trial = study.best_trial
        summaries[model_name] = {
            "study_name": study_name,
            "best_params": dict(best_trial.params),
            "best_test_r2": float(best_trial.value),
            "best_cv_mean_r2": float(best_trial.user_attrs["cv_mean_r2"]),
            "completed_trials": len(complete_trials),
        }

    best_model = max(
        summaries,
        key=lambda name: summaries[name]["best_test_r2"],
    )
    best_params = {
        "best_model": best_model,
        "best_params": summaries[best_model]["best_params"],
        "best_test_r2": summaries[best_model]["best_test_r2"],
        "models": summaries,
    }
    best_params_path = Path(tuning_config["best_params_path"])
    best_params_path.parent.mkdir(parents=True, exist_ok=True)
    with best_params_path.open("w", encoding="utf-8") as handle:
        json.dump(best_params, handle, indent=2)

    print(json.dumps(best_params, indent=2), flush=True)
    if not skip_final_training:
        _run_final_training(resolved_config_path, best_params_path)
    return best_params


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune and train exam-score models.")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--n-trials", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-final-training", action="store_true")
    args = parser.parse_args()
    run_tuning(
        config_path=args.config,
        n_trials=args.n_trials,
        resume=args.resume,
        skip_final_training=args.skip_final_training,
    )


if __name__ == "__main__":
    main()
