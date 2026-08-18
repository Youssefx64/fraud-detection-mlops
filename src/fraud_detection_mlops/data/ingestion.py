"""Utilities for loading the project's raw fraud-detection data."""

from pathlib import Path

import pandas as pd

from fraud_detection_mlops.config import DATASET_PATH


def load_raw_data(path: Path = DATASET_PATH) -> pd.DataFrame:
    """Load raw fraud-detection records from a CSV file.

    Args:
        path: CSV dataset location. Defaults to the configured dataset path.

    Returns:
        Loaded dataset as a pandas DataFrame.

    Raises:
        FileNotFoundError: If the dataset does not exist.
    """
    # Raise a clear error before pandas attempts to read a missing source file.
    if not path.exists():
        raise FileNotFoundError(f"The dataset file does not exist at {path}")

    # The dataset is stored as comma-separated transaction records.
    return pd.read_csv(path)
