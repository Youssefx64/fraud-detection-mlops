"""Integration-style tests for the public prediction API endpoints."""

from fastapi.testclient import TestClient

from fraud_detection_mlops.api.main import app

# Reuse one in-process client for endpoint tests.
client = TestClient(app)


def sample_payload() -> dict:
    """Return a valid prediction request with all required model features."""
    return {
        **{f"V{i}": 0.0 for i in range(1, 29)},
        "Amount": 12000.0,
    }


def test_health() -> None:
    """Verify that the service exposes a healthy status endpoint."""
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_prediction() -> None:
    """Verify that a valid request returns a binary prediction and probability."""
    response = client.post(
        "/predict",
        json=sample_payload(),
    )

    assert response.status_code == 200

    data = response.json()

    assert data["prediction"] in [0, 1]
    assert 0 <= data["probability"] <= 1
