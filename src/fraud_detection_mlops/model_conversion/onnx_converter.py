"""Utilities for converting the production model from Joblib to ONNX."""

from pathlib import Path

import joblib
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

from fraud_detection_mlops.logger import get_logger

logger = get_logger(__name__)

FEATURE_NAMES = [f"V{i}" for i in range(1, 29)] + ["Amount"]


def convert_joblib_to_onnx(
    joblib_path: str | Path,
    onnx_path: str | Path,
) -> Path:
    """Convert a trained scikit-learn pipeline from Joblib to ONNX.

    The conversion uses the same named input features expected by the
    production pipeline, including V1..V28 and Amount.
    """
    joblib_path = Path(joblib_path)
    onnx_path = Path(onnx_path)

    if not joblib_path.exists():
        raise FileNotFoundError(f"Joblib model not found: {joblib_path}")

    logger.info("Loading trained model for ONNX conversion")
    model = joblib.load(joblib_path)

    # The production pipeline uses named DataFrame columns.
    # Providing the same names prevents skl2onnx from losing the
    # ColumnTransformer feature mapping.
    initial_types = [
        (feature_name, FloatTensorType([None, 1])) for feature_name in FEATURE_NAMES
    ]

    logger.info(
        "Converting Joblib model to ONNX",
        extra={
            "joblib_path": str(joblib_path),
            "onnx_path": str(onnx_path),
        },
    )

    onnx_model = convert_sklearn(
        model,
        initial_types=initial_types,
        target_opset=17,
        options={id(model): {"zipmap": False}},
    )

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    onnx_path.write_bytes(onnx_model.SerializeToString())

    logger.info(
        "ONNX model created successfully",
        extra={
            "onnx_path": str(onnx_path),
            "size_bytes": onnx_path.stat().st_size,
        },
    )

    return onnx_path
