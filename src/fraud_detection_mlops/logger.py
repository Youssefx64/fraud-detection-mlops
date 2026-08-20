"""Centralized logging helper for the fraud-detection MLOps system."""

import logging
import sys


def get_logger(name: str = "fraud_detection_mlops") -> logging.Logger:
    """Return a configured logger instance with standardized formatting.

    Args:
        name: Name of the calling module, typically ``__name__``.

    Returns:
        Configured Logger instance with standard stdout handler.
    """
    logger = logging.getLogger(name)

    if not logger.handlers:
        logger.setLevel(logging.INFO)

        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(logging.INFO)

        formatter = logging.Formatter(
            fmt="[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger
