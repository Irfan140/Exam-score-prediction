from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PredictionForm(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gender: Literal["male", "female"]
    ethnicity: Literal["group A", "group B", "group C", "group D", "group E"]
    parental_level_of_education: Literal[
        "associate's degree",
        "bachelor's degree",
        "high school",
        "master's degree",
        "some college",
        "some high school",
    ]
    lunch: Literal["free/reduced", "standard"]
    test_preparation_course: Literal["none", "completed"]
    reading_score: float = Field(ge=0, le=100, allow_inf_nan=False)
    writing_score: float = Field(ge=0, le=100, allow_inf_nan=False)
