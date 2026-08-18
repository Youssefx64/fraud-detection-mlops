"""Baseline model construction and training for fraud detection."""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from fraud_detection_mlops.config import config
from fraud_detection_mlops.features.preprocessing import build_preprocessor

# Keep column names configuration-driven so training matches data preparation.
TARGET_COLUMN = config["preprocessing"]["target_column"]
ID_COLUMN = config["preprocessing"]["id_column"]


def build_model() -> Pipeline:
    """Build an unfitted preprocessing and logistic-regression pipeline.

    Returns:
        Pipeline that transforms features before fitting the baseline classifier.
    """

    return Pipeline(
        steps=[
            # Apply the same feature transformations during fitting and inference.
            ("preprocessor", build_preprocessor()),
            (
                "model",
                LogisticRegression(
                    # Allow sufficient optimization iterations for convergence.
                    max_iter=1000,
                    # Make stochastic solver behavior reproducible.
                    random_state=42,
                ),
            ),
        ]
    )


def train_model(train_df: pd.DataFrame) -> Pipeline:
    """Fit the baseline fraud classifier on labeled training records.

    Args:
        train_df: Training data containing configured target and identifier
            columns along with model features.

    Returns:
        Fitted preprocessing and classification pipeline.

    Raises:
        KeyError: If the configured target or identifier column is absent.
    """

    # The label and transaction ID must not be used as predictive features.
    X_train = train_df.drop(columns=[TARGET_COLUMN, ID_COLUMN])
    y_train = train_df[TARGET_COLUMN]

    pipeline = build_model()
    pipeline.fit(X_train, y_train)

    return pipeline
