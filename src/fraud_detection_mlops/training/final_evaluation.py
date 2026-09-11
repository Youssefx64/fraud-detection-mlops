"""Final test-set evaluation and persistence for the selected model."""

import joblib
import pandas as pd

from fraud_detection_mlops.config import (
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    config,
)
from fraud_detection_mlops.logger import get_logger
from fraud_detection_mlops.model_conversion.onnx_converter import convert_joblib_to_onnx
from fraud_detection_mlops.model_conversion.onnx_validator import validate_onnx_model
from fraud_detection_mlops.storage.object_storage import upload_model
from fraud_detection_mlops.training.evaluate import evaluate_model
from fraud_detection_mlops.training.tracking import (
    log_final_run,
    register_model,
)
from fraud_detection_mlops.training.train import train_model

logger = get_logger(__name__)


def run_final_evaluation(model_name: str):
    """Train a selected model on train+val and evaluate it once on held-out test data.

    Args:
        model_name: Name of the supported classifier to train and evaluate.

    Returns:
        Tuple of (fitted model pipeline, test-set metrics dict, MLflow run_id).
    """

    # Load splits: test data stays untouched until after the final model is trained.
    train_df = pd.read_csv(PROCESSED_DATA_DIR / "train.csv")
    val_df = pd.read_csv(PROCESSED_DATA_DIR / "validation.csv")
    test_df = pd.read_csv(PROCESSED_DATA_DIR / "test.csv")

    # Combine train and validation sets for final training
    train_val_df = pd.concat([train_df, val_df], ignore_index=True)

    logger.info(
        "Training final model '%s' on train + validation dataset (%d rows)...",
        model_name,
        len(train_val_df),
    )
    model = train_model(train_val_df, model_name)

    logger.info(
        "Evaluating final model on untouched test dataset (%d rows)...", len(test_df)
    )
    metrics = evaluate_model(model, test_df)

    # Persist the complete fitted pipeline for API inference
    output_dir = PROJECT_ROOT / config["model"]["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / f"{config['model']['name']}.joblib"
    joblib.dump(model, model_path)
    logger.info("Fitted model artifact saved to: %s", model_path)

    # Convert the final Joblib model to ONNX for efficient CPU inference.
    onnx_path = output_dir / f"{config['model']['name']}.onnx"

    convert_joblib_to_onnx(
        joblib_path=model_path,
        onnx_path=onnx_path,
    )

    # Verify that ONNX produces the same predictions as the original model.
    validate_onnx_model(
        joblib_path=model_path,
        onnx_path=onnx_path,
        data=test_df,
    )

    logger.info(
        "ONNX model validated successfully: %s",
        onnx_path,
    )

    # Attempt to upload to object storage without failing the whole pipeline if credentials are missing
    try:
        upload_model(
            onnx_path,
            f"models/{onnx_path.name}",
        )
        logger.info("Model uploaded to object storage: %s", f"models/{onnx_path.name}")
    except Exception as e:  # noqa: BLE001
        logger.warning("Skipping model cloud upload: %s", e)

    # Log dedicated final MLflow run and register explicitly using run_id
    run_id = log_final_run(model, metrics, model_name)
    register_model(run_id=run_id)
    logger.info(
        "Final model registered in MLflow Registry with explicit run_id: %s", run_id
    )

    return model, metrics, run_id


if __name__ == "__main__":
    from fraud_detection_mlops.training.cv_pipeline import run_cross_validation
    from fraud_detection_mlops.training.model_selection import (
        ModelSelectionPolicy,
        select_best_model,
    )

    logger.info("Running cross-validation to dynamically select best model...")
    results = run_cross_validation()
    policy = ModelSelectionPolicy()
    best_model = select_best_model(results, policy)

    logger.info("Dynamically selected model: %s", best_model)
    model, metrics, run_id = run_final_evaluation(best_model)
    logger.info("Final Test Metrics: %s", metrics)


# تئهيبلرزنمبيلا
#ىزءنتلارىيئب 
#تنءبلارژٰ