"""Orchestration for training and tracking all candidate classifiers."""

import pandas as pd

from fraud_detection_mlops.config import PROCESSED_DATA_DIR
from fraud_detection_mlops.training.evaluate import evaluate_model
from fraud_detection_mlops.training.tracking import (
    log_training_run,
    setup_mlflow,
)
from fraud_detection_mlops.training.train import train_model

# Evaluate each supported candidate under the same training workflow.
MODEL_NAMES = [
    "logistic_regression",
    "random_forest",
    "xgboost",
]


def run_training() -> None:
    """Train, validate, and log every supported candidate model to MLflow."""

    # Configure MLflow before any candidate starts a tracked run.
    setup_mlflow()

    # Use a fixed validation split for directly comparable candidate metrics.
    train_df = pd.read_csv(PROCESSED_DATA_DIR / "train.csv")

    validation_df = pd.read_csv(PROCESSED_DATA_DIR / "validation.csv")

    for model_name in MODEL_NAMES:

        print(f"\n{'=' * 60}")
        print(f"Training: {model_name}")
        print(f"{'=' * 60}")

        # Fit and evaluate each classifier with shared prepared data.
        model = train_model(
            train_df,
            model_name,
        )

        metrics = evaluate_model(
            model,
            validation_df,
        )

        log_training_run(
            model=model,
            metrics=metrics,
            model_name=model_name,
        )

    print("\nAll model experiments completed.")
