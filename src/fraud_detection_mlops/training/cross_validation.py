"""Cross-validation utilities for comparing candidate classifiers."""

import pandas as pd

from sklearn.model_selection import StratifiedKFold, cross_validate

from fraud_detection_mlops.config import config
from fraud_detection_mlops.training.train import build_model


# Reuse configured column names from the data-preparation workflow.
TARGET_COLUMN = config["preprocessing"]["target_column"]
ID_COLUMN = config["preprocessing"]["id_column"]

# Score both threshold-based classification quality and probability ranking.
SCORING = {
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}


def cross_validate_model(
    train_df: pd.DataFrame,
    model_name: str,
    n_splits: int = 5,
    random_state: int = 42,
) -> dict[str, float]:
    """Run stratified cross-validation and aggregate candidate model metrics.

    Args:
        train_df: Labeled training data containing target and identifier columns.
        model_name: Name of the supported classifier to evaluate.
        n_splits: Number of stratified folds.
        random_state: Seed that makes shuffled folds reproducible.

    Returns:
        Mean and standard deviation for every configured scoring metric.
    """

    # Exclude labels and identifiers before evaluating predictive features.
    X = train_df.drop(columns=[TARGET_COLUMN, ID_COLUMN])
    y = train_df[TARGET_COLUMN]

    model = build_model(model_name)

    # Preserve fraud-class proportions in every shuffled validation fold.
    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )

    results = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=SCORING,
        n_jobs=-1,
    )

    # Summarize fold-level scores for model selection decisions.
    return {
        f"{metric}_mean": results[f"test_{metric}"].mean()
        for metric in SCORING
    } | {
        f"{metric}_std": results[f"test_{metric}"].std()
        for metric in SCORING
    }
