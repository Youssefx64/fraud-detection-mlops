"""Dataset profiling utilities that write exploratory CSV reports."""

from pathlib import Path

import pandas as pd


def generate_profile(df: pd.DataFrame, output_dir: Path) -> None:
    """Generate dataset-profile CSV files in the requested output directory.

    The reports describe column metadata, numerical statistics, and the fraud
    target distribution.

    Args:
        df: Transaction dataset to profile. It must include a ``Class`` column.
        output_dir: Directory where the generated CSV reports are saved.

    Raises:
        KeyError: If the required ``Class`` target column is missing.
    """

    # Allow profiling to run in a fresh pipeline workspace.
    output_dir.mkdir(parents=True, exist_ok=True)

    # Capture structural information that helps identify data-completeness issues.
    profile = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "missing_values": df.isnull().sum(),
            "unique_values": df.nunique(),
            "memory_usage_mb": df.memory_usage(deep=True) / (1024**2),
        }
    )

    profile.to_csv(output_dir / "data_profile.csv")

    # Transpose the summary so each numerical column occupies a single row.
    df.describe().T.to_csv(output_dir / "statistics.csv")

    # Record class balance because fraud data is typically highly imbalanced.
    target_distribution = (
        df["Class"].value_counts().rename_axis("Class").reset_index(name="count")
    )

    # Include the relative share alongside raw class counts for easier comparison.
    target_distribution["percentage"] = target_distribution["count"] / len(df) * 100

    target_distribution.to_csv(
        output_dir / "target_distribution.csv",
        index=False,
    )
