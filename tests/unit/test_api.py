"""Unit tests for the Fraud Detection API."""

from unittest.mock import MagicMock, patch

import numpy as np
from fastapi.testclient import TestClient

from fraud_detection_mlops.api.main import app

client = TestClient(app)


def sample_payload() -> dict:
    """Return a valid sample transaction payload."""
    return {
        **{f"V{i}": 0.0 for i in range(1, 29)},
        "Amount": 12000.0,
    }


def test_health():
    """Verify that the health endpoint returns a healthy status."""
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model"] == "fraud_detection_model"
    assert response.json()["runtime"] == "onnxruntime"


@patch("fraud_detection_mlops.api.main.load_model")
def test_prediction(mock_load_model):
    """Verify fraud prediction using a mocked ONNX Runtime session."""
    mock_session = MagicMock()

    mock_session.run.return_value = [
        np.array([[0]]),
        np.array([[0.8, 0.2]]),
    ]

    mock_load_model.return_value = mock_session

    response = client.post(
        "/predict",
        json=sample_payload(),
    )

    assert response.status_code == 200
    assert response.json() == {
        "prediction": 0,
        "probability": 0.2,
    }

    mock_session.run.assert_called_once()


@patch("fraud_detection_mlops.api.main.MODEL_PATH")
def test_health_without_model_file(mock_model_path):
    """Verify health endpoint works without requiring the ONNX model file."""
    mock_model_path.exists.return_value = False

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
