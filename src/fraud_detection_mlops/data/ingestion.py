from pathlib import Path

import pandas as pd

from fraud_detection_mlops.config import DATASET_PATH


def load_raw_data(path: Path = DATASET_PATH) -> pd.DataFrame:
    """
    Load the raw fraud detection dataset.

    Args:
        path: Path to the raw dataset.

    Returns:
        Loaded dataset as a pandas DataFrame.

    Raises:
        FileNotFoundError: If the dataset does not exist.
    """
    if not path.exists():
        raise FileNotFoundError(f"The dataset file does not exist at {path}")

    return pd.read_csv(path)
