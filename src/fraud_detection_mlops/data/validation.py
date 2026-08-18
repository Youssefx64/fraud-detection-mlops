"""Schemas and validation helpers for the raw fraud-detection dataset."""

import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Column, DataFrameSchema

# The source dataset contains 28 anonymized numerical features.
FEATURE_COLUMNS = [f"V{i}" for i in range(1, 29)]


def create_raw_data_schema() -> DataFrameSchema:
    """Build the Pandera schema expected for unprocessed transaction data.

    The schema requires the transaction identifier, all anonymized features,
    a non-negative transaction amount, and a binary fraud label.
    """
    columns = {
        "id": Column(int, nullable=False),
        **{feature: Column(float, nullable=False) for feature in FEATURE_COLUMNS},
        "Amount": Column(float, nullable=False, checks=pa.Check.ge(0)),
        "Class": Column(
            int,
            nullable=False,
            checks=pa.Check.isin([0, 1]),
        ),
    }

    return DataFrameSchema(
        columns,
        # Reject unexpected fields and preserve the input dtypes during validation.
        strict=True,
        coerce=False,
    )


def validate_raw_data(df: pd.DataFrame) -> pd.DataFrame:
    """Validate raw transaction data and return it unchanged when valid.

    Args:
        df: Raw transaction records to validate.

    Returns:
        The validated input dataframe.

    Raises:
        pandera.errors.SchemaError: If the dataframe violates the raw-data schema.
    """
    schema = create_raw_data_schema()
    return schema.validate(df)
