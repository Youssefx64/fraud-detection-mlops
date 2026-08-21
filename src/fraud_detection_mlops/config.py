"""Centralized paths and YAML configuration for the fraud-detection project."""

from pathlib import Path

import yaml
from dotenv import load_dotenv

# Paths are resolved from this module so they remain stable across working directories.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"

# Load environment variables from .env file into os.environ at import time
load_dotenv(PROJECT_ROOT / ".env")



def load_config(path: Path) -> dict:
    """Load and safely parse a YAML configuration file.

    Args:
        path: Filesystem path to the YAML configuration file.

    Returns:
        Parsed configuration data.

    Raises:
        FileNotFoundError: If the configuration file does not exist.
        yaml.YAMLError: If the YAML content cannot be parsed.
    """
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


# Load once at import time to provide shared project settings and data locations.
config = load_config(CONFIG_PATH)

RAW_DATA_DIR = PROJECT_ROOT / config["data"]["raw_dir"]
PROCESSED_DATA_DIR = PROJECT_ROOT / config["data"]["processed_dir"]
DATASET_PATH = RAW_DATA_DIR / config["data"]["dataset_filename"]
