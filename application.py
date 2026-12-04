from pathlib import Path

import uvicorn
from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from src.pipeline.predict_pipeline import CustomData, PredictPipeline
from src.schemas import PredictionForm


PROJECT_ROOT = Path(__file__).resolve().parent

app = FastAPI()
application = app
app.mount("/static", StaticFiles(directory=PROJECT_ROOT / "static"), name="static")
templates = Jinja2Templates(directory=PROJECT_ROOT / "templates")


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={},
    )


@app.get("/predictdata", response_class=HTMLResponse, name="predict_form")
def predict_form(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="home.html",
        context={"results": None},
    )


@app.post("/predictdata", response_class=HTMLResponse, name="predict_datapoint")
def predict_datapoint(
    request: Request,
    form_data: PredictionForm = Form(),
):
    data = CustomData(
        gender=form_data.gender,
        race_ethnicity=form_data.ethnicity,
        parental_level_of_education=form_data.parental_level_of_education,
        lunch=form_data.lunch,
        test_preparation_course=form_data.test_preparation_course,
        reading_score=form_data.reading_score,
        writing_score=form_data.writing_score,
    )
    prediction = PredictPipeline().predict(data.get_data_as_data_frame())

    return templates.TemplateResponse(
        request=request,
        name="home.html",
        context={"results": prediction[0]},
    )


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
