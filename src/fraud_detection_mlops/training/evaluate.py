"""Evaluation utilities for trained fraud-detection classifiers."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from fraud_detection_mlops.config import config
from fraud_detection_mlops.logger import get_logger

logger = get_logger(__name__)

# Use the same configured columns as the training workflow.
TARGET_COLUMN = config["preprocessing"]["target_column"]
ID_COLUMN = config["preprocessing"]["id_column"]


def evaluate_model(
    model: Pipeline,
    df: pd.DataFrame,
) -> dict[str, float]:
    """Evaluate a trained model and return threshold and ranking metrics.

    Args:
        model: Fitted classification pipeline that supports class probabilities.
        df: Labeled evaluation data containing configured target and identifier
            columns.

    Returns:
        Precision, recall, F1, ROC-AUC, and precision-recall AUC scores.

    Raises:
        KeyError: If the configured target or identifier column is absent.
    """

    # Prevent the target and transaction ID from influencing evaluation features.
    X = df.drop(columns=[TARGET_COLUMN, ID_COLUMN])
    y = df[TARGET_COLUMN]

    # Class labels drive threshold metrics; probabilities support ranking metrics.
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    metrics = {
        "precision": float(precision_score(y, predictions)),
        "recall": float(recall_score(y, predictions)),
        "f1_score": float(f1_score(y, predictions)),
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "pr_auc": float(average_precision_score(y, probabilities)),
    }

    logger.info("Evaluation metrics summary: %s", metrics)
    logger.debug("Classification report:\n%s", classification_report(y, predictions))
    logger.debug("Confusion matrix:\n%s", confusion_matrix(y, predictions))

    return metrics

