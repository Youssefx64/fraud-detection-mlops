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
) -> str:
    """Log a fitted candidate model, its parameters, and validation metrics to MLflow.

    Args:
        model: Fitted pipeline to log as an MLflow model artifact.
        metrics: Named evaluation metrics for the training run.
        model_name: Candidate name used to identify the MLflow run.

    Returns:
        The run_id of the logged candidate run.
    """

    setup_mlflow()
    with mlflow.start_run(run_name=f"candidate_{model_name}") as run:
        mlflow.log_param("model_name", model_name)
        mlflow.log_param("run_type", "candidate")

        model_params = model.named_steps["model"].get_params()
        mlflow.log_params(model_params)
        mlflow.log_metrics(metrics)

        mlflow.sklearn.log_model(
            model,
            artifact_path="fraud-detection-model",
            serialization_format="skops",
            skops_trusted_types=[
                "xgboost.core.Booster",
                "xgboost.sklearn.XGBClassifier",
            ],
        )
        return run.info.run_id


def log_final_run(
    model: Pipeline,
    metrics: dict[str, float],
    model_name: str,
) -> str:
    """Log the final production model trained on combined train+val data to MLflow.

    Args:
        model: Final fitted model pipeline.
        metrics: Test set evaluation metrics.
        model_name: Name of the selected candidate architecture.

    Returns:
        The explicit run_id of the final production training run.
    """

    setup_mlflow()
    with mlflow.start_run(run_name=f"final_production_{model_name}") as run:
        mlflow.log_param("model_name", model_name)
        mlflow.log_param("run_type", "final_production")

        model_params = model.named_steps["model"].get_params()
        mlflow.log_params(model_params)

        # Prefix metrics with test_ for clarity in MLflow UI
        test_metrics = {
            f"test_{k}" if not k.startswith("test_") else k: float(v)
            for k, v in metrics.items()
        }
        mlflow.log_metrics(test_metrics)

        mlflow.sklearn.log_model(
            model,
            artifact_path="fraud-detection-model",
            serialization_format="skops",
            skops_trusted_types=[
                "xgboost.core.Booster",
                "xgboost.sklearn.XGBClassifier",
            ],
        )
        return run.info.run_id



def register_model(
    run_id: str,
    registry_name: str = config["model"]["name"],
) -> None:
    """Register a specific MLflow run in the model registry using its explicit run_id.

    Args:
        run_id: Explicit run ID whose logged model artifact should be registered.
        registry_name: Registered model name in MLflow Model Registry.
    """

    setup_mlflow()

    # Register the complete pipeline artifact logged under the explicit run_id.
    model_uri = f"runs:/{run_id}/fraud-detection-model"

    mlflow.register_model(
        model_uri=model_uri,
        name=registry_name,
    )

