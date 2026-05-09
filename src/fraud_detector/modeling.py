from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .metrics import compute_metrics, optimize_threshold_by_cost


@dataclass
class ModelEvaluation:
    model_name: str
    threshold: float
    validation_cost: float
    metrics: Dict[str, float]


def build_logistic_pipeline(random_state: int) -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )


def build_xgboost_model(scale_pos_weight: float, random_state: int):
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise ImportError(
            "xgboost is required to train the XGBoost model. Install dependencies with Poetry."
        ) from exc

    return XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="binary:logistic",
        eval_metric="aucpr",
        random_state=random_state,
        n_jobs=-1,
        scale_pos_weight=scale_pos_weight,
    )


def predict_scores(model, X: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


def evaluate_model(
    model,
    model_name: str,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    false_negative_cost: float,
    false_positive_cost: float,
) -> ModelEvaluation:
    y_scores = predict_scores(model, X_val)

    best_threshold, best_cost = optimize_threshold_by_cost(
        y_true=y_val.to_numpy(),
        y_score=y_scores,
        false_negative_cost=false_negative_cost,
        false_positive_cost=false_positive_cost,
    )

    metrics = compute_metrics(y_val.to_numpy(), y_scores, best_threshold)
    metrics["expected_cost"] = float(best_cost)

    return ModelEvaluation(
        model_name=model_name,
        threshold=best_threshold,
        validation_cost=float(best_cost),
        metrics=metrics,
    )


def build_candidate_models(
    scale_pos_weight: float, random_state: int
) -> Dict[str, object]:
    models: Dict[str, object] = {
        "logistic_regression": build_logistic_pipeline(random_state=random_state),
    }

    try:
        models["xgboost"] = build_xgboost_model(
            scale_pos_weight=scale_pos_weight,
            random_state=random_state,
        )
    except Exception:
        pass

    return models
