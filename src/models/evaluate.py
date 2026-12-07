"""Evaluation helpers for the baseline models."""

import numpy as np
from sklearn.metrics import (
    accuracy_score, brier_score_loss, mean_absolute_error, mean_squared_error,
    precision_score, recall_score, roc_auc_score,
)


def evaluate_dnf(y_true, probabilities):
    """Summarize DNF probabilities and classifications at the 0.5 threshold."""
    predicted = np.asarray(probabilities) >= 0.5
    result = {
        "rows": len(y_true),
        "dnf_rate": float(np.mean(y_true)),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "brier": float(brier_score_loss(y_true, probabilities)),
    }
    if len(np.unique(y_true)) == 2:
        result["roc_auc"] = float(roc_auc_score(y_true, probabilities))
    return result


def evaluate_finish_time(y_true, predictions):
    """Report time errors, including the mean error as a percentage of actual time."""
    actual = np.asarray(y_true, dtype=float)
    if not np.isfinite(actual).all() or (actual <= 0).any():
        raise ValueError("Actual finish times must be finite and greater than zero for percentage error.")
    predicted = np.asarray(predictions, dtype=float)
    mae = mean_absolute_error(actual, predicted)
    rmse = mean_squared_error(actual, predicted)
    return {
        "rows": len(actual),
        "mae_hours": float(mae),
        "rmse_hours": float(np.sqrt(rmse)),
        "mape_percent": float(np.mean(np.abs(actual - predicted) / actual) * 100),
    }