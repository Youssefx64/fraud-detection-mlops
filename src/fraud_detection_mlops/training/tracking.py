"""MLflow configuration and logging helpers for model training runs."""

import mlflow
import mlflow.sklearn
from sklearn.pipeline import Pipeline

from fraud_detection_mlops.config import PROJECT_ROOT, config

# Store experiment metadata in a project-local SQLite database.
MLFLOW_DB_PATH = PROJECT_ROOT / "mlflow.db"
TRACKING_URI = f"sqlite:///{MLFLOW_DB_PATH}"

# The experiment name is shared with the project's YAML configuration.
EXPERIMENT_NAME = config["mlflow"]["experiment_name"]


def setup_mlflow() -> None:
    """Configure MLflow to use the project's local tracking experiment."""

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)


def log_training_run(
    model: Pipeline,
    metrics: dict[str, float],
    model_name: str,
) -> None:
    """Log a fitted model, its parameters, and validation metrics to MLflow.

    Args:
        model: Fitted pipeline to log as an MLflow model artifact.
        metrics: Named evaluation metrics for the training run.
        model_name: Candidate name used to identify the MLflow run.
    """

    # Use the candidate name so the latest run can be located for registration.
    with mlflow.start_run(run_name=model_name):

        mlflow.log_param(
            "model_name",
            model_name,
        )

        # Log estimator settings separately from the serialized full pipeline.
        model_params = model.named_steps["model"].get_params()

        mlflow.log_params(model_params)
        mlflow.log_metrics(metrics)

        # Preserve preprocessing and estimator together for consistent inference.
        mlflow.sklearn.log_model(
            model,
            name="fraud-detection-model",
            serialization_format="skops",
            skops_trusted_types=[
                "xgboost.core.Booster",
                "xgboost.sklearn.XGBClassifier",
            ],
        )


def register_model(
    model_name: str,
) -> None:
    """Register the most recent named MLflow run in the model registry.

    Args:
        model_name: Candidate run name whose latest logged model is registered.

    Raises:
        ValueError: If the configured experiment or named run cannot be found.
    """

    from mlflow import MlflowClient

    # Query MLflow directly to identify the most recent run for this candidate.
    client = MlflowClient()

    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)

    if experiment is None:
        raise ValueError(f"Experiment '{EXPERIMENT_NAME}' not found.")

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=f"tags.mlflow.runName = '{model_name}'",
        order_by=["start_time DESC"],
        max_results=1,
    )

    if not runs:
        raise ValueError(f"No MLflow run found for '{model_name}'.")

    run_id = runs[0].info.run_id

    # Register the complete pipeline artifact logged under the selected run.
    model_uri = f"runs:/{run_id}/fraud-detection-model"

    mlflow.register_model(
        model_uri=model_uri,
        name="fraud_detection_model",
    )
