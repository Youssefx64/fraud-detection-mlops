"""Diagnostic checks for potential target leakage in transaction data."""

import pandas as pd

# These columns are excluded when comparing duplicate feature vectors.
TARGET_COLUMN = "Class"
ID_COLUMN = "id"


def audit_data_leakage(df: pd.DataFrame) -> None:
    """Print diagnostic signals that may indicate data leakage.

    Args:
        df: Labeled transaction data containing the target and identifier
            columns.

    Raises:
        KeyError: If the target or identifier column is missing.
    """

    print("=== Data Leakage Audit ===")

    # Confirm the label values represented in the supplied dataset.
    print(f"Target unique values: {df[TARGET_COLUMN].unique()}")

    # A strong identifier/label relationship may indicate a non-generalizable key.
    id_target_correlation = df[ID_COLUMN].corr(df[TARGET_COLUMN])
    print(f"ID/Target correlation: {id_target_correlation:.6f}")

    # Rank numerical features by absolute association with the fraud target.
    numeric_features = df.select_dtypes(include="number").columns

    correlations = (
        df[numeric_features]
        .corr()[TARGET_COLUMN]
        .drop(TARGET_COLUMN)
        .abs()
        .sort_values(ascending=False)
    )

    print("\nTop feature/target correlations:")
    print(correlations.head(10))

    # Compare duplicate feature vectors for contradictory target labels.
    feature_columns = [
        column for column in df.columns if column not in [TARGET_COLUMN, ID_COLUMN]
    ]

    duplicated_features = df.duplicated(
        subset=feature_columns,
        keep=False,
    )

    print(f"\nDuplicate feature rows: " f"{duplicated_features.sum()}")

    if duplicated_features.any():
        conflicting = (
            df.loc[duplicated_features]
            .groupby(feature_columns)[TARGET_COLUMN]
            .nunique()
        )

        conflicts = (conflicting > 1).sum()

        print(f"Conflicting duplicate feature rows: {conflicts}")

    print("\nLeakage audit completed.")
