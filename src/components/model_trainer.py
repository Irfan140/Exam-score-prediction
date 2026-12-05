import sys
from pathlib import Path
from typing import Any, Mapping

from catboost import CatBoostRegressor
from sklearn.ensemble import (
    AdaBoostRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from src.exception import CustomException
from src.logger import logging

from src.utils import save_object


MODEL_REGISTRY = {
    "RandomForestRegressor": RandomForestRegressor,
    "DecisionTreeRegressor": DecisionTreeRegressor,
    "GradientBoostingRegressor": GradientBoostingRegressor,
    "LinearRegression": LinearRegression,
    "XGBRegressor": XGBRegressor,
    "CatBoostRegressor": CatBoostRegressor,
    "AdaBoostRegressor": AdaBoostRegressor,
}


def create_model(
    model_name: str,
    model_config: Mapping[str, Any],
    params: Mapping[str, Any] | None = None,
) -> Any:
    specification = model_config["models"][model_name]
    class_name = specification["class"]
    try:
        model_class = MODEL_REGISTRY[class_name]
    except KeyError as error:
        raise ValueError(f"Unknown model class {class_name!r} for {model_name}.") from error
    model_params = dict(specification.get("init_params", {}))
    model_params.update(params or {})
    return model_class(**model_params)


class ModelTrainer:
    def __init__(
        self,
        model_config: Mapping[str, Any],
        trained_model_path: str | Path,
    ):
        self.model_config = model_config
        self.trained_model_path = Path(trained_model_path)

    def _create_models(
        self,
        params_by_model: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        params_by_model = params_by_model or {}
        models = {}
        for name in self.model_config["models"]:
            models[name] = create_model(
                name,
                self.model_config,
                params=params_by_model.get(name),
            )
        return models

    def initiate_model_trainer(
        self,
        train_array,
        test_array,
        params_by_model: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        try:
            logging.info("Split training and test input data")
            X_train,y_train,X_test,y_test=(
                train_array[:,:-1],
                train_array[:,-1],
                test_array[:,:-1],
                test_array[:,-1]
            )
            models = self._create_models(params_by_model)
            model_report: dict[str, Any] = {}
            for name, model in models.items():
                model.fit(X_train, y_train)
                train_predictions = model.predict(X_train)
                test_predictions = model.predict(X_test)
                model_report[name] = {
                    "train": self._metrics(y_train, train_predictions),
                    "test": self._metrics(y_test, test_predictions),
                }

            best_model_name = max(
                model_report,
                key=lambda model_name: model_report[model_name]["test"]["r2"],
            )
            best_model_score = model_report[best_model_name]["test"]["r2"]
            best_model = models[best_model_name]

            if best_model_score < float(self.model_config["best_score_threshold"]):
                raise CustomException("No best model found")
            logging.info(f"Best model found  on both training and testing dataset")

            save_object(
                file_path=self.trained_model_path,
                obj=best_model
            )
            selected_params = dict(params_by_model or {}).get(best_model_name, {})
            return {
                "best_model": best_model_name,
                "best_params": selected_params,
                "best_test_r2": best_model_score,
                "model_path": str(self.trained_model_path),
                "metrics": model_report,
            }
        except Exception as e:
            raise CustomException(e,sys)

    @staticmethod
    def _metrics(actual, predictions) -> dict[str, float]:
        return {
            "r2": float(r2_score(actual, predictions)),
            "rmse": float(mean_squared_error(actual, predictions) ** 0.5),
            "mae": float(mean_absolute_error(actual, predictions)),
        }
