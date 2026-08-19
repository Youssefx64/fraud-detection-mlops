"""Candidate model construction and training for fraud detection."""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from fraud_detection_mlops.config import config
from fraud_detection_mlops.features.preprocessing import build_preprocessor

# Use shared configuration to keep training aligned with data preparation.
TARGET_COLUMN = config["preprocessing"]["target_column"]
ID_COLUMN = config["preprocessing"]["id_column"]


def build_model(model_name: str) -> Pipeline:
    """Build an unfitted preprocessing pipeline for a named classifier.

    Args:
        model_name: One of ``logistic_regression``, ``random_forest``, or
            ``xgboost``.

    Returns:
        Pipeline that preprocesses features before classifier training.

    Raises:
        ValueError: If ``model_name`` is not a supported candidate.
    """

    # Candidate estimators share the same preprocessing and reproducible seeds.
    models = {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            random_state=42,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            n_jobs=-1,
        ),
        "xgboost": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            n_jobs=-1,
            eval_metric="logloss",
        ),
    }

    if model_name not in models:
        raise ValueError(
            f"Unknown model: {model_name}. " f"Available models: {list(models)}"
        )

    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", models[model_name]),
        ]
    )


def train_model(
    train_df: pd.DataFrame,
    model_name: str,
) -> Pipeline:
    """Fit a selected classifier on labeled training records.

    Args:
        train_df: Training data containing features, target, and identifier.
        model_name: Name of the supported candidate classifier to train.

    Returns:
        Fitted preprocessing and classification pipeline.
    """

    # Prevent the label and transaction identifier from becoming model features.
    X_train = train_df.drop(columns=[TARGET_COLUMN, ID_COLUMN])
    y_train = train_df[TARGET_COLUMN]

    pipeline = build_model(model_name)
    pipeline.fit(X_train, y_train)

    return pipeline
