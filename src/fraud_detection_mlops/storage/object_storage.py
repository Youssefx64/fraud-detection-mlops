"""Object storage utilities for uploading and downloading model artifacts."""

import os
from pathlib import Path

import boto3
from botocore.client import Config

from fraud_detection_mlops.logger import get_logger

logger = get_logger(__name__)


def get_s3_client():
    """Create an S3-compatible client for iDrive E2."""
    return boto3.client(
        "s3",
        endpoint_url=os.environ["IDRIVE_ENDPOINT_URL"],
        region_name=os.environ["IDRIVE_REGION"],
        aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
        config=Config(signature_version="s3v4"),
    )


def upload_model(
    model_path: str | Path,
    object_key: str,
) -> None:
    """Upload an ONNX model artifact to iDrive E2."""
    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    bucket = os.environ["IDRIVE_BUCKET"]

    client = get_s3_client()

    logger.info(
        "Uploading ONNX model to object storage",
        extra={
            "bucket": bucket,
            "object_key": object_key,
        },
    )

    client.upload_file(
        str(model_path),
        bucket,
        object_key,
    )

    logger.info(
        "ONNX model uploaded successfully",
        extra={
            "bucket": bucket,
            "object_key": object_key,
        },
    )
