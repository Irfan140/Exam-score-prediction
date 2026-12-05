"""MLflow tracking with DagsHub credentials and a local SQLite fallback."""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import unquote, urlsplit


SECRET_NAMES = (
    "MLFLOW_TRACKING_URI",
    "MLFLOW_TRACKING_USERNAME",
    "MLFLOW_TRACKING_PASSWORD",
)
_WARNED_TRACKING_FAILURE = False


def load_environment(env_file: str | Path = ".env") -> None:
    """Load local dotenv values and optional Kaggle Secrets."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        pass
    else:
        load_dotenv(dotenv_path=env_file, override=False)
    _load_kaggle_secrets()


def _load_kaggle_secrets() -> None:
    """Read configured tracking credentials from Kaggle Secrets."""
    if not (os.getenv("KAGGLE_KERNEL_RUN_TYPE") or os.getenv("KAGGLE_URL_BASE")):
        return
    try:
        from kaggle_secrets import UserSecretsClient
    except ImportError:
        return

    client = UserSecretsClient()
    for name in SECRET_NAMES:
        if os.getenv(name):
            continue
        try:
            value = client.get_secret(name)
        except Exception:
            continue
        if value:
            os.environ[name] = value


def _is_remote_uri(uri: str) -> bool:
    return urlsplit(uri).scheme in {"http", "https", "databricks"}


def _select_uri(
    config_uri: str | None,
    local_uri: str | None,
) -> str:
    """Prefer explicit environment settings, otherwise use local without credentials."""
    environment_uri = os.getenv("MLFLOW_TRACKING_URI")
    if environment_uri:
        return environment_uri

    has_credentials = bool(
        os.getenv("MLFLOW_TRACKING_USERNAME")
        or os.getenv("MLFLOW_TRACKING_PASSWORD")
    )
    if config_uri and _is_remote_uri(config_uri) and not has_credentials and local_uri:
        return local_uri
    selected_uri = config_uri or local_uri
    if not selected_uri:
        raise ValueError(
            "Set mlflow.tracking_uri in configs/train.yaml or provide a local "
            "mlflow.local_tracking_uri."
        )
    return selected_uri


def _resolve_tracking_config(
    config_uri: str | None = None,
    local_uri: str | None = None,
) -> tuple[str, str | None]:
    """Resolve MLflow metadata and artifact locations."""
    uri = _select_uri(config_uri, local_uri)
    if uri.startswith(("sqlite:", "http://", "https://", "databricks://")):
        return uri, None

    if uri.startswith("file:"):
        path_value = unquote(urlsplit(uri).path)
        if (
            os.name == "nt"
            and len(path_value) > 2
            and path_value[0] == "/"
            and path_value[2] == ":"
        ):
            path_value = path_value[1:]
        artifacts_dir = Path(path_value).expanduser().resolve()
    elif "://" not in uri:
        artifacts_dir = Path(uri).expanduser().resolve()
    else:
        return uri, None

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    database_path = artifacts_dir.parent / "mlflow.db"
    database_path.parent.mkdir(parents=True, exist_ok=True)
    tracking_uri = f"sqlite:///{database_path.as_posix()}?timeout=60"
    return tracking_uri, artifacts_dir.as_uri()


def get_tracking_uri(
    config_uri: str | None = None,
    local_uri: str | None = None,
) -> str:
    """Return the environment URI, configured URI, or local fallback."""
    return _resolve_tracking_config(config_uri, local_uri)[0]


class MLflowTracker:
    """Small wrapper around one MLflow run."""

    def __init__(
        self,
        enabled: bool,
        tracking_uri: str | None,
        experiment_name: str,
        run_name: str | None = None,
        local_tracking_uri: str | None = None,
    ) -> None:
        self.enabled = enabled
        self.run_name = run_name
        self.tracking_uri: str | None = None
        self.artifact_location: str | None = None
        self._mlflow: Any | None = None
        self._active = False
        if enabled:
            self.tracking_uri, self.artifact_location = _resolve_tracking_config(
                tracking_uri, local_tracking_uri
            )
            self._configure(experiment_name)

    def _configure(self, experiment_name: str) -> None:
        try:
            import mlflow
        except ImportError as error:
            self.enabled = False
            raise RuntimeError(
                "MLflow is enabled but is not installed. Install requirements.txt."
            ) from error
        self._mlflow = mlflow
        try:
            mlflow.set_tracking_uri(self.tracking_uri)
            if self.artifact_location:
                client = mlflow.tracking.MlflowClient()
                if client.get_experiment_by_name(experiment_name) is None:
                    try:
                        client.create_experiment(
                            name=experiment_name,
                            artifact_location=self.artifact_location,
                        )
                    except mlflow.exceptions.MlflowException:
                        if client.get_experiment_by_name(experiment_name) is None:
                            raise
            mlflow.set_experiment(experiment_name)
        except Exception as error:
            self._disable_tracking("configure", error)

    def _disable_tracking(self, operation: str, error: Exception) -> None:
        """Fail remote runs rather than silently dropping their tracking data."""
        global _WARNED_TRACKING_FAILURE
        remote_tracking = bool(
            self.tracking_uri and _is_remote_uri(self.tracking_uri)
        )
        if not _WARNED_TRACKING_FAILURE:
            response = "failing this run" if remote_tracking else "continuing without tracking"
            warnings.warn(
                f"MLflow {operation} failed; {response}: "
                f"{type(error).__name__}: {error}",
                stacklevel=2,
            )
            _WARNED_TRACKING_FAILURE = True
        was_active = self._active
        self.enabled = False
        self._active = False
        if was_active and self._mlflow is not None:
            try:
                self._mlflow.end_run()
            except Exception:
                pass
        if remote_tracking:
            raise RuntimeError(
                f"Remote MLflow {operation} failed; refusing to continue without "
                "tracking. Check the tracking URI and credentials."
            ) from error

    def start_run(self) -> None:
        """Start an MLflow run when tracking is enabled."""
        if self.enabled and self._mlflow is not None and not self._active:
            try:
                self._mlflow.start_run(run_name=self.run_name)
                self._active = True
            except Exception as error:
                self._disable_tracking("start_run", error)

    def end_run(self) -> None:
        """Close the active MLflow run."""
        if self.enabled and self._mlflow is not None and self._active:
            try:
                self._mlflow.end_run()
                self._active = False
            except Exception as error:
                self._disable_tracking("end_run", error)

    def log_params(self, params: Mapping[str, Any]) -> None:
        """Log primitive parameters for the active run."""
        if self.enabled and self._mlflow is not None:
            try:
                self._mlflow.log_params(_serializable_mapping(params))
            except Exception as error:
                self._disable_tracking("log_params", error)

    def log_metrics(
        self,
        metrics: Mapping[str, float],
        step: int | None = None,
    ) -> None:
        """Log scalar metrics for the active run."""
        if self.enabled and self._mlflow is not None:
            cleaned = {name: float(value) for name, value in metrics.items()}
            try:
                self._mlflow.log_metrics(cleaned, step=step)
            except Exception as error:
                self._disable_tracking("log_metrics", error)

    def log_artifact(
        self,
        path: str | Path,
        artifact_path: str | None = None,
    ) -> None:
        """Log an artifact file or directory."""
        if self.enabled and self._mlflow is not None:
            try:
                self._mlflow.log_artifact(str(path), artifact_path=artifact_path)
            except Exception as error:
                self._disable_tracking("log_artifact", error)

    def __enter__(self) -> "MLflowTracker":
        self.start_run()
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.end_run()


def _serializable_mapping(
    values: Mapping[str, Any],
) -> dict[str, str | int | float | bool]:
    result: dict[str, str | int | float | bool] = {}
    for key, value in values.items():
        if isinstance(value, (str, int, float, bool)):
            result[str(key)] = value
        elif value is not None:
            result[str(key)] = str(value)
    return result
