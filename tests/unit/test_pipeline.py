import pandas as pd
import pytest

from fraud_detection_mlops.config import config
from fraud_detection_mlops.data.quality import run_quality_checks
from fraud_detection_mlops.training.model_selection import (
    ModelSelectionPolicy,
    passes_quality_gates,
    select_best_model,
)
from fraud_detection_mlops.training.train import build_model, train_model


def make_synthetic_df(n_rows: int = 20) -> pd.DataFrame:
    """Generate a small synthetic DataFrame for fast unit testing."""
    data = {
        "id": list(range(1, n_rows + 1)),
        **{f"V{i}": [float(i * 0.1)] * n_rows for i in range(1, 29)},
        "Amount": [10.0 * (i + 1) for i in range(n_rows)],
        "Class": [0 if i % 2 == 0 else 1 for i in range(n_rows)],
    }
    return pd.DataFrame(data)


def test_model_selection_policy_from_config():
    policy = ModelSelectionPolicy()
    assert policy.primary_metric == config["selection"]["primary_metric"]
    assert policy.min_precision == config["selection"]["min_precision"]
    assert policy.min_recall == config["selection"]["min_recall"]


def test_passes_quality_gates():
    policy = ModelSelectionPolicy(
        primary_metric="pr_auc",
        min_precision=0.95,
        min_recall=0.99,
    )

    good_metrics = {
        "precision_mean": 0.96,
        "recall_mean": 0.995,
        "pr_auc_mean": 0.98,
    }
    bad_metrics = {
        "precision_mean": 0.90,
        "recall_mean": 0.995,
        "pr_auc_mean": 0.98,
    }

    assert passes_quality_gates(good_metrics, policy) is True
    assert passes_quality_gates(bad_metrics, policy) is False


def test_select_best_model():
    policy = ModelSelectionPolicy(
        primary_metric="pr_auc",
        min_precision=0.95,
        min_recall=0.99,
    )

    results = {
        "logistic_regression": {
            "precision_mean": 0.96,
            "recall_mean": 0.991,
            "pr_auc_mean": 0.95,
        },
        "xgboost": {
            "precision_mean": 0.97,
            "recall_mean": 0.992,
            "pr_auc_mean": 0.99,
        },
        "random_forest": {
            "precision_mean": 0.91,  # fails gate
            "recall_mean": 0.995,
            "pr_auc_mean": 0.995,
        },
    }

    best_model = select_best_model(results, policy)
    assert best_model == "xgboost"


def test_synthetic_train_model():
    df = make_synthetic_df(n_rows=20)
    model = train_model(df, "logistic_regression")

    X = df.drop(columns=["id", "Class"])
    preds = model.predict(X)
    probs = model.predict_proba(X)

    assert len(preds) == 20
    assert probs.shape == (20, 2)


def test_data_quality_checks():
    df = make_synthetic_df(n_rows=20)
    # Should pass without exception
    run_quality_checks(df)

    invalid_df = df.copy()
    invalid_df.loc[0, "Amount"] = -5.0
    with pytest.raises(ValueError, match="Negative transaction amounts detected"):
        run_quality_checks(invalid_df)
