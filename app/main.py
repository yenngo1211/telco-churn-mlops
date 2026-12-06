from contextlib import asynccontextmanager
import logging

import pandas as pd

from fastapi import FastAPI, Request

from app.schemas import CustomerInput, PredictionOutput
from src.models.predict import load_model, predict
from src.utils.prediction_logger import log_prediction


logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):

    app.state.pipeline = load_model()

    yield

    app.state.pipeline = None


app = FastAPI(
    title="Telco Customer Churn API",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/")
def root():

    return {"message": "Churn Prediction API"}


@app.get("/health")
def health():

    return {"status": "healthy"}


@app.post("/predict", response_model=PredictionOutput)
def predict_customer(
    customer: CustomerInput,
    request: Request
):

    # 1. Prepare input
    input_data = customer.model_dump()

    data = pd.DataFrame([input_data])

    # 2. Load pipeline from application state
    pipeline = request.app.state.pipeline

    # 3. Make prediction
    result = predict(pipeline, data)

    probability = float(result["churn_probability"].iloc[0])

    prediction = int(result["churn_prediction"].iloc[0])

    # 4. Log prediction
    try:

        log_prediction(
            input_data=input_data,
            probability=probability,
            prediction=prediction
        )

    except OSError:

        logger.exception("Failed to save prediction log")

    # 5. Return response
    return PredictionOutput(
        churn_probability=probability,
        churn_prediction=prediction
    )