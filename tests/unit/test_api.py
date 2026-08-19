from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from fraud_detection_mlops.api.main import app

client = TestClient(app)


def sample_payload() -> dict:
    return {
        **{f"V{i}": 0.0 for i in range(1, 29)},
        "Amount": 12000.0,
    }


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


@patch("fraud_detection_mlops.api.main.load_model")
def test_prediction(mock_load_model):
    mock_model = MagicMock()

    mock_model.predict.return_value = [0]
    mock_model.predict_proba.return_value = [[0.8, 0.2]]

    mock_load_model.return_value = mock_model

    response = client.post(
        "/predict",
        json=sample_payload(),
    )

    assert response.status_code == 200

    data = response.json()

    assert data["prediction"] == 0
    assert data["probability"] == 0.2
