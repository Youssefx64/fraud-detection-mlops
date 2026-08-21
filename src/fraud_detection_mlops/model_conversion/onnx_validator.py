"""Validation utilities for Joblib and ONNX model equivalence."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import onnxruntime as ort

from fraud_detection_mlops.logger import get_logger

logger = get_logger(__name__)

FEATURE_NAMES = [f"V{i}" for i in range(1, 29)] + ["Amount"]


def validate_onnx_model(
    joblib_path: str | Path,
    onnx_path: str | Path,
    data: pd.DataFrame,
) -> None:
    """Verify that ONNX predictions match the original Joblib model."""
    logger.info("Validating ONNX predictions against Joblib")

    joblib_model = joblib.load(joblib_path)

    X = data[FEATURE_NAMES].astype(np.float32)

    sklearn_predictions = joblib_model.predict(X)

    session = ort.InferenceSession(
        str(onnx_path),
        providers=["CPUExecutionProvider"],
    )

    input_names = {input_tensor.name for input_tensor in session.get_inputs()}

    onnx_inputs = {name: X[[name]].to_numpy(dtype=np.float32) for name in input_names}

    outputs = session.run(None, onnx_inputs)

    onnx_predictions = outputs[0].reshape(-1)

    agreement = np.mean(sklearn_predictions == onnx_predictions)

    logger.info(
        "ONNX validation completed",
        extra={
            "samples": len(X),
            "label_agreement": float(agreement),
        },
    )

    if agreement != 1.0:
        mismatches = np.where(sklearn_predictions != onnx_predictions)[0]

        raise RuntimeError(
            "ONNX validation failed: " f"{len(mismatches)} prediction mismatches."
        )

    logger.info("ONNX validation PASSED")
