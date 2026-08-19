"""Orchestration for cross-validating and selecting candidate models."""

import pandas as pd

from fraud_detection_mlops.config import PROCESSED_DATA_DIR
from fraud_detection_mlops.training.cross_validation import (
    cross_validate_model,
)
from fraud_detection_mlops.training.model_selection import (
    ModelSelectionPolicy,
    select_best_model,
)


# Candidate classifiers evaluated under the same cross-validation procedure.
MODEL_NAMES = [
    "logistic_regression",
    "random_forest",
    "xgboost",
]


def run_cross_validation() -> dict[str, dict[str, float]]:
    """Cross-validate all candidates and print the policy-selected model.

    Returns:
        Aggregated cross-validation metrics keyed by model name.
    """

    # Cross-validation is performed only on the training split.
    train_df = pd.read_csv(
        PROCESSED_DATA_DIR / "train.csv"
    )

    results = {}

    for model_name in MODEL_NAMES:

        print(f"\n{'=' * 60}")
        print(f"Cross-validation: {model_name}")
        print(f"{'=' * 60}")

        metrics = cross_validate_model(
            train_df=train_df,
            model_name=model_name,
        )

        results[model_name] = metrics

        for name, value in metrics.items():
            print(f"{name}: {value:.6f}")

    # Apply configured fraud-detection quality gates before ranking candidates.
    policy = ModelSelectionPolicy()

    best_model = select_best_model(
        results,
        policy,
    )

    print(f"\n{'=' * 60}")
    print(f"Selected model: {best_model}")
    print(f"{'=' * 60}")

    return results


if __name__ == "__main__":
    # Enable this module to run as a standalone cross-validation command.
    run_cross_validation()
