"""FastAPI application that serves fraud-detection model predictions."""

from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI

from fraud_detection_mlops.config import PROJECT_ROOT, config
from fraud_detection_mlops.api.schemas import (
    FraudPredictionRequest,
    FraudPredictionResponse,
)

# Load the configured production model once when the API process starts.
MODEL_PATH = (
    PROJECT_ROOT / config["model"]["output_dir"] / f"{config['model']['name']}.joblib"
)

model = None


def load_model():
    global model

    if model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

        model = joblib.load(MODEL_PATH)

    return model


app = FastAPI(
    title="Fraud Detection API",
    version="0.1.0",
)


@app.get("/")
def root() -> dict:
    """Return a short service-identification message."""
    return {"message": "Welcome to the Fraud Detection API"}


@app.get("/health")
def health_check() -> dict:
    """Report service availability and the configured model name."""
    return {
        "status": "healthy",
        "model": config["model"]["name"],
    }


@app.post("/predict", response_model=FraudPredictionResponse)
def predict(
    request: FraudPredictionRequest,
) -> FraudPredictionResponse:
    """Generate a fraud prediction and positive-class probability.

    Args:
        request: Validated transaction features supplied by the API client.

    Returns:
        Binary fraud prediction together with its probability.
    """
    model = load_model()

    # Convert the validated request into the tabular shape expected by sklearn.
    data = request.model_dump()

    df = pd.DataFrame([data])

    # Return the model's binary class and probability for the fraud class.
    prediction = int(model.predict(df)[0])

    probability = float(model.predict_proba(df)[0][1])

    return FraudPredictionResponse(
        prediction=prediction,
        probability=probability,
    )
