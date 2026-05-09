from dataclasses import dataclass


@dataclass(frozen=True)
class DatasetConfig:
    data_url: str = (
        "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
    )
    target_column: str = "Class"
    test_size: float = 0.2
    validation_size: float = 0.2
    random_state: int = 42


@dataclass(frozen=True)
class CostConfig:
    false_negative_cost: float = 10.0
    false_positive_cost: float = 1.0


@dataclass(frozen=True)
class TrainingConfig:
    mlflow_experiment_name: str = "fraud-detector"
    mlflow_tracking_uri: str = "file:./mlruns"
    model_output_path: str = "artifacts/model.joblib"
    report_output_path: str = "artifacts/report.json"
    random_state: int = 42
