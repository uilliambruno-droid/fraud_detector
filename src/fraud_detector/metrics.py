from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def expected_cost(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    false_negative_cost: float,
    false_positive_cost: float,
) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    false_negatives = np.sum((y_true == 1) & (y_pred == 0))
    false_positives = np.sum((y_true == 0) & (y_pred == 1))

    return float(
        false_negatives * false_negative_cost + false_positives * false_positive_cost
    )


def compute_metrics(
    y_true: np.ndarray, y_score: np.ndarray, threshold: float
) -> Dict[str, float]:
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    y_pred = (y_score >= threshold).astype(int)

    return {
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def optimize_threshold_by_cost(
    y_true: np.ndarray,
    y_score: np.ndarray,
    false_negative_cost: float,
    false_positive_cost: float,
    num_thresholds: int = 200,
) -> Tuple[float, float]:
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    best_threshold = 0.5
    best_cost = float("inf")

    for threshold in np.linspace(0.01, 0.99, num_thresholds):
        y_pred = (y_score >= threshold).astype(int)
        cost = expected_cost(
            y_true=y_true,
            y_pred=y_pred,
            false_negative_cost=false_negative_cost,
            false_positive_cost=false_positive_cost,
        )
        if cost < best_cost:
            best_cost = cost
            best_threshold = float(threshold)

    return best_threshold, best_cost
