"""Policy-based selection of cross-validated fraud-detection models."""

from dataclasses import dataclass, field

from fraud_detection_mlops.config import config


@dataclass(frozen=True)
class ModelSelectionPolicy:
    """Define minimum quality gates and the ranking metric for model selection."""

    primary_metric: str = field(
        default_factory=lambda: config["selection"]["primary_metric"]
    )
    min_precision: float = field(
        default_factory=lambda: float(config["selection"]["min_precision"])
    )
    min_recall: float = field(
        default_factory=lambda: float(config["selection"]["min_recall"])
    )



def passes_quality_gates(
    metrics: dict[str, float],
    policy: ModelSelectionPolicy,
) -> bool:
    """Return whether aggregated metrics satisfy the policy's quality gates.

    Args:
        metrics: Cross-validation metrics keyed by metric name and statistic.
        policy: Minimum precision and recall requirements to enforce.
    """

    return (
        metrics["precision_mean"] >= policy.min_precision
        and metrics["recall_mean"] >= policy.min_recall
    )


def select_best_model(
    results: dict[str, dict[str, float]],
    policy: ModelSelectionPolicy | None = None,
) -> str:
    """Select the best quality-gated model by its primary mean metric.

    Args:
        results: Cross-validation metrics for each candidate model.
        policy: Optional ranking and quality-gate policy.

    Returns:
        Name of the highest-ranked model that passes all quality gates.

    Raises:
        ValueError: If no candidate model satisfies the quality gates.
    """

    # Use default fraud-detection quality gates unless a caller supplies others.
    policy = policy or ModelSelectionPolicy()

    eligible_models = {
        model_name: metrics
        for model_name, metrics in results.items()
        if passes_quality_gates(metrics, policy)
    }

    if not eligible_models:
        raise ValueError("No model passed the quality gates.")

    # Rank only eligible models by the configured cross-validation mean metric.
    return max(
        eligible_models,
        key=lambda model_name: eligible_models[model_name][
            f"{policy.primary_metric}_mean"
        ],
    )
