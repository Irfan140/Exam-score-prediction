"""Thin orchestration for the exam-score training components."""

from __future__ import annotations

from typing import Any, Mapping

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer


class TrainingPipeline:
    def __init__(self, config: Mapping[str, Any]) -> None:
        self.config = config

    def run(
        self,
        params_by_model: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        train_path, test_path = DataIngestion(self.config["data"]).initiate_data_ingestion()
        train_array, test_array, _ = DataTransformation(
            self.config["data"],
            self.config["paths"]["preprocessor"],
        ).initiate_data_transformation(train_path, test_path)
        return ModelTrainer(
            self.config["model"],
            self.config["paths"]["model"],
        ).initiate_model_trainer(
            train_array,
            test_array,
            params_by_model=params_by_model,
        )
