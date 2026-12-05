# Repository Guidelines

## Project Structure

This repository predicts `math_score` from the configured student features. Root entry points are `train.py`, `tune.py`, and `evaluate.py`. Keep data ingestion, preprocessing, model fitting, tracking, and tuning in `src/`; configure features, model search spaces, MLflow, and runtime paths in `configs/`. The FastAPI app remains in `application.py` with templates under `templates/`.

Training data is `notebook/data/stud.csv`. Runtime splits and model files belong in `artifacts/`, reports in `outputs/`, and MLflow and Optuna state in `experiments/`. Keep these generated outputs and credentials out of source control.

## Configuration and Models

- The target, 80/20 split, random seed, source path, and feature lists live in `configs/data.yaml`.
- The seven estimator classes and Optuna search spaces live in `configs/model.yaml`.
- Run, output, MLflow, and tuning settings live in `configs/train.yaml`.
- Keep model preprocessing behavior compatible with the existing numeric and categorical pipelines.
- Keep DagsHub credentials in an untracked `.env` file or Kaggle Secrets.

## Commands

Run these from the repository root:

```bash
uv sync
python -m compileall train.py tune.py evaluate.py src
python tune.py --config configs/train.yaml
python train.py --config configs/train.yaml
python evaluate.py --config configs/train.yaml
uvicorn application:app --host 0.0.0.0 --port 8000
```

Use `tune.py --resume` to continue the latest journaled study for each model, `--n-trials` to change the completed-trial target, and `--skip-final-training` to leave the final fit to a later command.

## Style and Changes

Use four spaces, `snake_case` for functions and variables, and `PascalCase` for classes. Read paths and estimator settings from YAML instead of adding them to source modules. Keep changes focused and use Conventional Commit messages such as `feat: add Optuna tuning`.

## Data and Secrets

Do not commit `.env`, tokens, generated CSV or pickle files, `outputs/`, `experiments/`, local `data/`, logs, or Python bytecode. `.env.example` contains placeholders only. The Kaggle notebook is uploaded manually and expects Internet access; this tabular workload runs on CPU.
