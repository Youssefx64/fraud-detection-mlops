import pandas as pd

from fraud_detection_mlops.logger import get_logger

logger = get_logger(__name__)

# These columns are excluded when comparing duplicate feature vectors.
TARGET_COLUMN = "Class"
ID_COLUMN = "id"


def audit_data_leakage(df: pd.DataFrame) -> None:
    """Diagnostic audit to detect potential data leakage signals.

    Args:
        df: Labeled transaction dataset containing target and identifier columns.

    Raises:
        KeyError: If target or identifier column is absent.
    """

    logger.info("=== Starting Data Leakage Audit ===")

    # Confirm the label values represented in the supplied dataset.
    logger.info("Target unique values: %s", df[TARGET_COLUMN].unique())

    # A strong identifier/label relationship may indicate a non-generalizable key.
    id_target_correlation = df[ID_COLUMN].corr(df[TARGET_COLUMN])
    logger.info("ID/Target correlation: %.6f", id_target_correlation)

    # Rank numerical features by absolute association with the fraud target.
    numeric_features = df.select_dtypes(include="number").columns

    correlations = (
        df[numeric_features]
        .corr()[TARGET_COLUMN]
        .drop(TARGET_COLUMN)
        .abs()
        .sort_values(ascending=False)
    )

    logger.info(
        "Top 5 feature/target correlations:\n%s", correlations.head(5).to_string()
    )

    # Compare duplicate feature vectors for contradictory target labels.
    feature_columns = [
        column for column in df.columns if column not in [TARGET_COLUMN, ID_COLUMN]
    ]

    duplicated_features = df.duplicated(
        subset=feature_columns,
        keep=False,
    )

    logger.info("Duplicate feature rows: %d", duplicated_features.sum())

    if duplicated_features.any():
        conflicting = (
            df.loc[duplicated_features]
            .groupby(feature_columns)[TARGET_COLUMN]
            .nunique()
        )

        conflicts = (conflicting > 1).sum()
        logger.info("Conflicting duplicate feature rows: %d", conflicts)

    logger.info("Leakage audit completed successfully.")
