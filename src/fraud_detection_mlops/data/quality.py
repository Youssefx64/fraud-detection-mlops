import pandas as pd

from fraud_detection_mlops.logger import get_logger

logger = get_logger(__name__)



def run_quality_checks(df: pd.DataFrame) -> None:
    """Verify completeness, uniqueness, and domain constraints in a dataset.

    Args:
        df: Validated transaction records to inspect.

    Raises:
        ValueError: If missing values, duplicate records or identifiers, invalid
            fraud labels, or negative transaction amounts are found.
    """

    # Report only columns that contain missing values to make remediation clear.
    if df.isnull().any().any():
        missing = df.isnull().sum()
        missing = missing[missing > 0]
        raise ValueError(f"Missing values detected:\n{missing}")

    # Exact duplicate records can bias downstream model training and evaluation.
    if df.duplicated().any():
        duplicate_count = df.duplicated().sum()
        raise ValueError(
            f"Duplicate rows detected: {duplicate_count}"
        )

    # Each transaction identifier must refer to exactly one transaction.
    if not df["id"].is_unique:
        raise ValueError("Duplicate IDs detected.")

    # Fraud labels are binary: 0 represents legitimate, 1 represents fraudulent.
    if not df["Class"].isin([0, 1]).all():
        raise ValueError("Invalid target values detected.")

    # Transaction amounts cannot be negative.
    if (df["Amount"] < 0).any():
        raise ValueError("Negative transaction amounts detected.")

    logger.info("Data quality checks passed successfully.")

