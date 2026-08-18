"""Feature-preprocessing utilities for fraud-detection model inputs."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

# Amount is on a different scale from the anonymized principal components.
SCALED_FEATURES = ["Amount"]

# The V columns are already transformed numerical features and need no scaling.
PASSTHROUGH_FEATURES = [f"V{i}" for i in range(1, 29)]


def build_preprocessor() -> ColumnTransformer:
    """Build the feature transformer used by downstream model pipelines.

    Transaction amounts are standardized, while the anonymized ``V1``–``V28``
    features are passed through unchanged. All other columns, including the
    target and identifier, are excluded.

    Returns:
        Unfitted column transformer for model input features.
    """

    return ColumnTransformer(
        transformers=[
            (
                "amount_scaler",
                StandardScaler(),
                SCALED_FEATURES,
            ),
            (
                "passthrough",
                "passthrough",
                PASSTHROUGH_FEATURES,
            ),
        ],
        # Exclude identifiers, labels, and any unexpected input columns.
        remainder="drop",
    )


def fit_preprocessor(
    train_df: pd.DataFrame,
) -> ColumnTransformer:
    """Fit the feature transformer using training data only.

    Fitting only on training records prevents validation or test-set statistics
    from leaking into model training.

    Args:
        train_df: Training dataset containing the configured feature columns.

    Returns:
        Fitted feature transformer.
    """

    # Build a fresh transformer so fitted statistics are specific to this split.
    preprocessor = build_preprocessor()
    preprocessor.fit(train_df)

    return preprocessor


def save_preprocessor(
    preprocessor: ColumnTransformer,
    output_path: Path,
) -> None:
    """Serialize a fitted feature transformer to disk with Joblib.

    Args:
        preprocessor: Fitted transformer to persist for inference or training.
        output_path: Destination path for the serialized artifact.
    """

    # Permit artifact creation in a previously empty output directory.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, output_path)
