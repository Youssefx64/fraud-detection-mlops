# Import Path for file system path operations
from pathlib import Path

# Import yaml for parsing YAML configuration files
import yaml

# Define the root directory of the project by navigating up two levels from the current file
PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Define the path to the main configuration file
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def load_config(path: Path) -> dict:
    """
    Load and parse a YAML configuration file.

    Args:
        path (Path): The file system path to the YAML configuration file

    Returns:
        dict: A dictionary containing the parsed configuration data
    """
    # Open the configuration file with UTF-8 encoding
    with path.open("r", encoding="utf-8") as file:
        # Parse and return the YAML content as a dictionary
        return yaml.safe_load(file)


# Load the main configuration file into a dictionary
config = load_config(CONFIG_PATH)

# Define the directory path for raw data using the configuration
RAW_DATA_DIR = PROJECT_ROOT / config["data"]["raw_dir"]

# Define the directory path for processed data using the configuration
PROCESSED_DATA_DIR = PROJECT_ROOT / config["data"]["processed_dir"]

# Define the full path to the dataset file using the configuration
DATASET_PATH = RAW_DATA_DIR / config["data"]["dataset_filename"]
