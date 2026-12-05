import sys
from pathlib import Path

import pandas as pd

from src.config import load_pipeline_config
from src.exception import CustomException
from src.utils import load_object


class PredictPipeline:
    def __init__(self, config_path: str | Path = "configs/train.yaml"):
        config = load_pipeline_config(config_path)
        self.model_path = config["paths"]["model"]
        self.preprocessor_path = config["paths"]["preprocessor"]

    def predict(self,features):
        try:
            print("Before Loading")
            model=load_object(file_path=self.model_path)
            preprocessor=load_object(file_path=self.preprocessor_path)
            print("After Loading")
            data_scaled=preprocessor.transform(features)
            if hasattr(data_scaled, "toarray"):
                data_scaled = data_scaled.toarray()
            preds=model.predict(data_scaled)
            return preds
        
        except Exception as e:
            raise CustomException(e,sys)



class CustomData:
    def __init__(  self,
        gender: str,
        race_ethnicity: str,
        parental_level_of_education,
        lunch: str,
        test_preparation_course: str,
        reading_score: int,
        writing_score: int):

        self.gender = gender

        self.race_ethnicity = race_ethnicity

        self.parental_level_of_education = parental_level_of_education

        self.lunch = lunch

        self.test_preparation_course = test_preparation_course

        self.reading_score = reading_score

        self.writing_score = writing_score

    def get_data_as_data_frame(self):
        try:
            custom_data_input_dict = {
                "gender": [self.gender],
                "race_ethnicity": [self.race_ethnicity],
                "parental_level_of_education": [self.parental_level_of_education],
                "lunch": [self.lunch],
                "test_preparation_course": [self.test_preparation_course],
                "reading_score": [self.reading_score],
                "writing_score": [self.writing_score],
            }

            return pd.DataFrame(custom_data_input_dict)

        except Exception as e:
            raise CustomException(e, sys)

