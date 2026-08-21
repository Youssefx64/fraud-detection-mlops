"""Upload the production ONNX model to object storage."""

from fraud_detection_mlops.storage.object_storage import upload_file

MODEL_PATH = "models/fraud_detection_model.onnx"

OBJECT_KEY = "fraud-detection-mlops/models/production/" "fraud_detection_model.onnx"


def main() -> None:
    """Upload the production model."""
    upload_file(MODEL_PATH, OBJECT_KEY)
    print(f"Uploaded: {OBJECT_KEY}")


if __name__ == "__main__":
    main()
