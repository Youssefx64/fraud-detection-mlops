"""Orchestration for cross-validating and selecting candidate models."""

import pandas as pd

from fraud_detection_mlops.config import PROCESSED_DATA_DIR
from fraud_detection_mlops.logger import get_logger
from fraud_detection_mlops.training.cross_validation import (
    cross_validate_model,
)
from fraud_detection_mlops.training.model_selection import (
    ModelSelectionPolicy,
    select_best_model,
)

logger = get_logger(__name__)

# Candidate classifiers evaluated under the same cross-validation procedure.
MODEL_NAMES = [
    "logistic_regression",
    "random_forest",
    "xgboost",
]


def run_cross_validation() -> dict[str, dict[str, float]]:
    """Cross-validate all candidates and evaluate candidate metrics.

    Returns:
        Aggregated cross-validation metrics keyed by model name.
    """

    # Cross-validation is performed only on the training split.
    train_df = pd.read_csv(PROCESSED_DATA_DIR / "train.csv")

    results = {}

    for model_name in MODEL_NAMES:
        logger.info("Running Stratified K-Fold cross-validation for: %s", model_name)

        metrics = cross_validate_model(
            train_df=train_df,
            model_name=model_name,
        )

        results[model_name] = metrics
        logger.info(
            "%s CV Results - precision_mean: %.6f, recall_mean: %.6f, pr_auc_mean: %.6f",
            model_name,
            metrics["precision_mean"],
            metrics["recall_mean"],
            metrics["pr_auc_mean"],
        )

    # Apply configured fraud-detection quality gates before ranking candidates.
    policy = ModelSelectionPolicy()
    best_model = select_best_model(results, policy)
    logger.info("Dynamic model selection completed. Selected winner: %s", best_model)

    return results


if __name__ == "__main__":
    # Enable this module to run as a standalone cross-validation CLI command.
    run_cross_validation()

