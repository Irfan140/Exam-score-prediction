import sys
from pathlib import Path
from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from src.exception import CustomException
from src.logger import logging


@dataclass
class DataIngestionConfig:
    source_data_path: Path
    train_data_path: Path
    test_data_path: Path
    raw_data_path: Path
    test_size: float
    random_state: int

class DataIngestion:
    def __init__(self, data_config: dict):
        output_paths = data_config["output_paths"]
        self.ingestion_config = DataIngestionConfig(
            source_data_path=Path(data_config["source_path"]),
            train_data_path=Path(output_paths["train_data"]),
            test_data_path=Path(output_paths["test_data"]),
            raw_data_path=Path(output_paths["raw_data"]),
            test_size=float(data_config["test_size"]),
            random_state=int(data_config["random_state"]),
        )

    def initiate_data_ingestion(self):
        logging.info("Entered the data ingestion method or component")
        try:
            df = pd.read_csv(self.ingestion_config.source_data_path)
            logging.info('Read the dataset as dataframe')

            self.ingestion_config.raw_data_path.parent.mkdir(
                parents=True, exist_ok=True
            )
            self.ingestion_config.train_data_path.parent.mkdir(
                parents=True, exist_ok=True
            )
            self.ingestion_config.test_data_path.parent.mkdir(
                parents=True, exist_ok=True
            )

            df.to_csv(self.ingestion_config.raw_data_path, index=False, header=True)

            logging.info("Train test split initiated")
            train_set, test_set = train_test_split(
                df,
                test_size=self.ingestion_config.test_size,
                random_state=self.ingestion_config.random_state,
            )

            train_set.to_csv(
                self.ingestion_config.train_data_path, index=False, header=True
            )

            test_set.to_csv(
                self.ingestion_config.test_data_path, index=False, header=True
            )

            logging.info("Inmgestion of the data iss completed")

            return(
                str(self.ingestion_config.train_data_path),
                str(self.ingestion_config.test_data_path),
            )
        except Exception as e:
            raise CustomException(e,sys)
