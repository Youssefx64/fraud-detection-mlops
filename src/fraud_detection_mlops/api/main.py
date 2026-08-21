"""FastAPI application that serves fraud-detection predictions using ONNX."""

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI

from fraud_detection_mlops.api.schemas import (
    FraudPredictionRequest,
    FraudPredictionResponse,
)
from fraud_detection_mlops.config import PROJECT_ROOT, config

FEATURE_NAMES = [f"V{i}" for i in range(1, 29)] + ["Amount"]

MODEL_PATH = (
    PROJECT_ROOT / config["model"]["output_dir"] / f"{config['model']['name']}.onnx"
)

session: ort.InferenceSession | None = None


def load_model() -> ort.InferenceSession:
    """Load the ONNX model once and reuse the runtime session."""
    global session

    if session is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"ONNX model not found: {MODEL_PATH}")

        session = ort.InferenceSession(
            str(MODEL_PATH),
            providers=["CPUExecutionProvider"],
        )

    return session


def request_to_onnx_inputs(
    request: FraudPredictionRequest,
) -> dict[str, np.ndarray]:
    """Convert an API request into ONNX Runtime inputs."""
    return {
        feature_name: np.array(
            [[getattr(request, feature_name)]],
            dtype=np.float32,
        )
        for feature_name in FEATURE_NAMES
    }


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
        "runtime": "onnxruntime",
    }


@app.post("/predict", response_model=FraudPredictionResponse)
def predict(
    request: FraudPredictionRequest,
) -> FraudPredictionResponse:
    """Generate a fraud prediction using the ONNX model."""
    model_session = load_model()

    inputs = request_to_onnx_inputs(request)

    outputs = model_session.run(None, inputs)

    prediction = int(np.asarray(outputs[0]).reshape(-1)[0])

    probability_output = np.asarray(outputs[1])

    if probability_output.ndim == 2:
        probability = float(probability_output[0][1])
    else:
        probability = float(probability_output.reshape(-1)[0])

    return FraudPredictionResponse(
        prediction=prediction,
        probability=probability,
    )
