"""Final test-set evaluation and persistence for the selected model."""

import pandas as pd
import joblib

from fraud_detection_mlops.config import (
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    config,
)
from fraud_detection_mlops.training.evaluate import evaluate_model
from fraud_detection_mlops.training.train import train_model


def run_final_evaluation(model_name: str):
    """Train a selected model and evaluate it once on held-out test data.

    Args:
        model_name: Name of the supported classifier to train and evaluate.

    Returns:
        The fitted model pipeline and its test-set metrics.
    """

    # Test data stays untouched until after the final model has been trained.
    train_df = pd.read_csv(PROCESSED_DATA_DIR / "train.csv")
    test_df = pd.read_csv(PROCESSED_DATA_DIR / "test.csv")

    model = train_model(train_df, model_name)

    metrics = evaluate_model(model, test_df)

    return model, metrics


if __name__ == "__main__":
    # Set the model selected by the preceding validation workflow.
    model_name = "random_forest"

    model, metrics = run_final_evaluation(model_name)

    # Persist the complete fitted pipeline for API inference.
    output_dir = PROJECT_ROOT / config["model"]["output_dir"]

    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = output_dir / f"{config['model']['name']}.joblib"

    joblib.dump(model, model_path)

    print(f"\nModel saved to: {model_path}")

    print("\nFinal Test Metrics:")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")
