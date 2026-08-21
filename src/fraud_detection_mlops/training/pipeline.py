import joblib
import pandas as pd

from fraud_detection_mlops.config import (
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    config,
)
from fraud_detection_mlops.logger import get_logger
from fraud_detection_mlops.training.cv_pipeline import run_cross_validation
from fraud_detection_mlops.training.evaluate import evaluate_model
from fraud_detection_mlops.training.final_evaluation import run_final_evaluation
from fraud_detection_mlops.training.model_selection import (
    ModelSelectionPolicy,
    select_best_model,
)
from fraud_detection_mlops.training.tracking import (
    log_training_run,
    setup_mlflow,
)
from fraud_detection_mlops.training.train import train_model

logger = get_logger(__name__)

# Supported candidate classifiers.
MODEL_NAMES = [
    "logistic_regression",
    "random_forest",
    "xgboost",
]


def run_training() -> None:
    """Train, validate, and log candidate models to MLflow."""

    setup_mlflow()
    train_df = pd.read_csv(PROCESSED_DATA_DIR / "train.csv")
    validation_df = pd.read_csv(PROCESSED_DATA_DIR / "validation.csv")

    for model_name in MODEL_NAMES:
        logger.info("Training candidate model: %s", model_name)
        model = train_model(train_df, model_name)
        metrics = evaluate_model(model, validation_df)
        run_id = log_training_run(model=model, metrics=metrics, model_name=model_name)
        logger.info(
            "Candidate '%s' logged to MLflow under run_id: %s", model_name, run_id
        )

    logger.info("Candidate training & validation tracking runs completed.")


def run_pipeline() -> dict:
    """Thin orchestration layer for candidate training, CV, selection, final training, MLflow tracking, and model registration.

    Returns:
        Summary dict containing best_model_name, test_metrics, and final run_id.
    """
    logger.info(
        "--- PIPELINE STAGE 1: Candidate Model Training & Validation Tracking ---"
    )
    run_training()

    logger.info("--- PIPELINE STAGE 2: Candidate Cross-Validation ---")
    cv_results = run_cross_validation()

    logger.info("--- PIPELINE STAGE 3: Dynamic Model Selection ---")
    policy = ModelSelectionPolicy()
    best_model_name = select_best_model(cv_results, policy)
    logger.info("Selected Best Model Candidate: %s", best_model_name)

    logger.info(
        "--- PIPELINE STAGE 4: Final Model Training (Train + Val) & Untouched Test Evaluation ---"
    )
    _, test_metrics, run_id = run_final_evaluation(best_model_name)

    logger.info(
        "--- PIPELINE STAGE 5: Saved Model Reload & Sample Inference Verification ---"
    )
    model_path = (
        PROJECT_ROOT
        / config["model"]["output_dir"]
        / f"{config['model']['name']}.joblib"
    )
    loaded_model = joblib.load(model_path)

    # Perform one real sample prediction using a sample record from test set
    test_df = pd.read_csv(PROCESSED_DATA_DIR / "test.csv")
    sample_row = test_df.iloc[[0]].drop(
        columns=[
            config["preprocessing"]["target_column"],
            config["preprocessing"]["id_column"],
        ]
    )
    prediction = int(loaded_model.predict(sample_row)[0])
    probability = float(loaded_model.predict_proba(sample_row)[0][1])

    logger.info("Sample inference verified successfully!")
    logger.info(
        "Sample prediction output - prediction=%d, probability=%.4f",
        prediction,
        probability,
    )

    return {
        "best_model_name": best_model_name,
        "test_metrics": test_metrics,
        "run_id": run_id,
        "sample_prediction": prediction,
        "sample_probability": probability,
    }


if __name__ == "__main__":
    run_pipeline()
