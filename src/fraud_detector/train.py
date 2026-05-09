from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd

from .config import CostConfig, DatasetConfig, TrainingConfig
from .data import clean_dataset, load_dataset, split_dataset
from .metrics import compute_metrics, expected_cost
from .modeling import build_candidate_models, evaluate_model, predict_scores


def _safe_import_mlflow():
    try:
        import mlflow
        import mlflow.sklearn
    except ImportError as exc:
        raise ImportError(
            "mlflow is required to run training. Install dependencies with Poetry."
        ) from exc
    return mlflow


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate fraud detection models."
    )
    parser.add_argument(
        "--data-url",
        type=str,
        default=DatasetConfig.data_url,
        help="Dataset URL.",
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default=TrainingConfig.mlflow_experiment_name,
        help="MLflow experiment name.",
    )
    parser.add_argument(
        "--tracking-uri",
        type=str,
        default=TrainingConfig.mlflow_tracking_uri,
        help="MLflow tracking URI.",
    )
    parser.add_argument(
        "--false-negative-cost",
        type=float,
        default=CostConfig.false_negative_cost,
        help="Business cost assigned to a false negative.",
    )
    parser.add_argument(
        "--false-positive-cost",
        type=float,
        default=CostConfig.false_positive_cost,
        help="Business cost assigned to a false positive.",
    )
    return parser.parse_args()


def _evaluate_candidates(
    X_train,
    y_train,
    X_val,
    y_val,
    false_negative_cost: float,
    false_positive_cost: float,
    random_state: int,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    positive_count = int(np.sum(y_train == 1))
    negative_count = int(np.sum(y_train == 0))
    scale_pos_weight = negative_count / max(positive_count, 1)

    models = build_candidate_models(
        scale_pos_weight=scale_pos_weight,
        random_state=random_state,
    )

    evaluations = {}
    for model_name, model in models.items():
        model.fit(X_train, y_train)
        evaluations[model_name] = evaluate_model(
            model=model,
            model_name=model_name,
            X_val=X_val,
            y_val=y_val,
            false_negative_cost=false_negative_cost,
            false_positive_cost=false_positive_cost,
        )

    best_model_name = min(
        evaluations,
        key=lambda name: evaluations[name].validation_cost,
    )

    return models, {
        "best_model_name": best_model_name,
        "evaluations": evaluations,
        "scale_pos_weight": scale_pos_weight,
    }


def run_training(args: argparse.Namespace) -> dict:
    dataset_config = DatasetConfig(data_url=args.data_url)
    training_config = TrainingConfig()

    df = clean_dataset(load_dataset(dataset_config.data_url))

    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(
        df=df,
        target_column=dataset_config.target_column,
        test_size=dataset_config.test_size,
        validation_size=dataset_config.validation_size,
        random_state=dataset_config.random_state,
    )

    models, selection = _evaluate_candidates(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        false_negative_cost=args.false_negative_cost,
        false_positive_cost=args.false_positive_cost,
        random_state=training_config.random_state,
    )

    best_model_name = selection["best_model_name"]
    best_model = models[best_model_name]
    best_evaluation = selection["evaluations"][best_model_name]

    X_train_val = pd.concat([X_train, X_val], axis=0)
    y_train_val = pd.concat([y_train, y_val], axis=0)

    best_model.fit(X_train_val, y_train_val)

    y_test_scores = predict_scores(best_model, X_test)
    threshold = best_evaluation.threshold
    y_test_pred = (y_test_scores >= threshold).astype(int)

    test_metrics = compute_metrics(y_test.to_numpy(), y_test_scores, threshold)
    test_metrics["expected_cost"] = expected_cost(
        y_true=y_test.to_numpy(),
        y_pred=y_test_pred,
        false_negative_cost=args.false_negative_cost,
        false_positive_cost=args.false_positive_cost,
    )

    report = {
        "selected_model": best_model_name,
        "selected_threshold": threshold,
        "validation_metrics": best_evaluation.metrics,
        "test_metrics": test_metrics,
        "costs": {
            "false_negative_cost": args.false_negative_cost,
            "false_positive_cost": args.false_positive_cost,
        },
    }

    model_path = Path(training_config.model_output_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, model_path)

    report_path = Path(training_config.report_output_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    mlflow = _safe_import_mlflow()
    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment_name)

    with mlflow.start_run(run_name="fraud_training"):
        mlflow.log_param("selected_model", best_model_name)
        mlflow.log_param("selected_threshold", threshold)
        mlflow.log_param("false_negative_cost", args.false_negative_cost)
        mlflow.log_param("false_positive_cost", args.false_positive_cost)
        mlflow.log_param("scale_pos_weight", selection["scale_pos_weight"])

        for metric_name, value in test_metrics.items():
            mlflow.log_metric(f"test_{metric_name}", float(value))

        for metric_name, value in best_evaluation.metrics.items():
            mlflow.log_metric(f"val_{metric_name}", float(value))

        mlflow.log_artifact(str(report_path))
        mlflow.sklearn.log_model(best_model, "model")

    return report


def main() -> None:
    args = parse_args()
    report = run_training(args)

    print("Training completed.")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
