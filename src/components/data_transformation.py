from dataclasses import dataclass
import sys
from pathlib import Path

import numpy as np 
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler

from src.exception import CustomException
from src.logger import logging
import os

from src.utils import save_object

@dataclass
class DataTransformationConfig:
    preprocessor_obj_file_path: Path

class DataTransformation:
    def __init__(self, data_config: dict, preprocessor_path: str | Path):
        self.data_config = data_config
        self.data_transformation_config = DataTransformationConfig(
            preprocessor_obj_file_path=Path(preprocessor_path)
        )

    def get_data_transformer_object(self):
        '''
        This function is responsible for data transformation
        
        '''
        try:
            numerical_columns = self.data_config["numerical_columns"]
            categorical_columns = self.data_config["categorical_columns"]
            preprocessing_config = self.data_config["preprocessing"]

            num_pipeline= Pipeline(
                steps=[
                ("imputer",SimpleImputer(
                    strategy=preprocessing_config["numerical_imputer_strategy"]
                )),
                ("scaler",StandardScaler(
                    with_mean=preprocessing_config["numerical_scaler_with_mean"]
                ))

                ]
            )

            cat_pipeline=Pipeline(

                steps=[
                ("imputer",SimpleImputer(
                    strategy=preprocessing_config["categorical_imputer_strategy"]
                )),
                ("one_hot_encoder",OneHotEncoder(
                    handle_unknown=preprocessing_config["categorical_handle_unknown"]
                )),
                ("scaler",StandardScaler(
                    with_mean=preprocessing_config["categorical_scaler_with_mean"]
                ))
                ]

            )

            logging.info(f"Categorical columns: {categorical_columns}")
            logging.info(f"Numerical columns: {numerical_columns}")

            preprocessor=ColumnTransformer(
                [
                ("num_pipeline",num_pipeline,numerical_columns),
                ("cat_pipelines",cat_pipeline,categorical_columns)

                ],
                sparse_threshold=float(preprocessing_config["sparse_threshold"]),
            )

            return preprocessor
        
        except Exception as e:
            raise CustomException(e,sys)
        
    def initiate_data_transformation(self,train_path,test_path):

        try:
            train_df=pd.read_csv(train_path)
            test_df=pd.read_csv(test_path)

            logging.info("Read train and test data completed")

            logging.info("Obtaining preprocessing object")

            preprocessing_obj=self.get_data_transformer_object()

            target_column_name = self.data_config["target_column"]

            input_feature_train_df=train_df.drop(columns=[target_column_name],axis=1)
            target_feature_train_df=train_df[target_column_name]

            input_feature_test_df=test_df.drop(columns=[target_column_name],axis=1)
            target_feature_test_df=test_df[target_column_name]

            logging.info(
                f"Applying preprocessing object on training dataframe and testing dataframe."
            )

            input_feature_train_arr=preprocessing_obj.fit_transform(input_feature_train_df)
            input_feature_test_arr=preprocessing_obj.transform(input_feature_test_df)

            if hasattr(input_feature_train_arr, "toarray"):
                input_feature_train_arr = input_feature_train_arr.toarray()
            if hasattr(input_feature_test_arr, "toarray"):
                input_feature_test_arr = input_feature_test_arr.toarray()
            train_arr = np.column_stack(
                (input_feature_train_arr, target_feature_train_df.to_numpy())
            )
            test_arr = np.column_stack(
                (input_feature_test_arr, target_feature_test_df.to_numpy())
            )

            logging.info(f"Saved preprocessing object.")

            self.data_transformation_config.preprocessor_obj_file_path.parent.mkdir(
                parents=True, exist_ok=True
            )
            save_object(

                file_path=self.data_transformation_config.preprocessor_obj_file_path,
                obj=preprocessing_obj

            )

            return (
                train_arr,
                test_arr,
                str(self.data_transformation_config.preprocessor_obj_file_path),
            )
        except Exception as e:
            raise CustomException(e,sys)
