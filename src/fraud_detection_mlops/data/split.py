"""Utilities for reproducibly splitting fraud-detection datasets."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def split_data(
    df: pd.DataFrame,
    output_dir: Path,
    test_size: float = 0.2,
    validation_size: float = 0.1,
    random_state: int = 42,
) -> None:
    """Split data into stratified train, validation, and test CSV files.

    Args:
        df: Dataset to split. It must contain the binary ``Class`` target.
        output_dir: Directory where ``train.csv``, ``validation.csv``, and
            ``test.csv`` are written.
        test_size: Fraction of records reserved for final testing.
        validation_size: Fraction of all records reserved for validation.
        random_state: Seed used to make the splits reproducible.

    Raises:
        ValueError: If either split size is outside ``(0, 1)`` or their sum is
            greater than or equal to one.
        KeyError: If the required ``Class`` target column is missing.
    """

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    if not 0 < validation_size < 1:
        raise ValueError("validation_size must be between 0 and 1.")

    if test_size + validation_size >= 1:
        raise ValueError("test_size + validation_size must be less than 1.")

    # Reserve the test set first while preserving the fraud-class proportions.
    train_val, test = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df["Class"],
        shuffle=True,
    )

    # Convert the overall validation fraction to its fraction of the remainder.
    relative_validation_size = validation_size / (1 - test_size)

    # Split the remaining records into train and validation sets with the same balance.
    train, validation = train_test_split(
        train_val,
        test_size=relative_validation_size,
        random_state=random_state,
        stratify=train_val["Class"],
    )

    # Support writing outputs when the target directory has not been created yet.
    output_dir.mkdir(parents=True, exist_ok=True)

    train.to_csv(output_dir / "train.csv", index=False)
    validation.to_csv(output_dir / "validation.csv", index=False)
    test.to_csv(output_dir / "test.csv", index=False)
