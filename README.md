# Fraud Detector

A professional, production-oriented machine learning project for credit card fraud detection based on the public Google-hosted dataset.

## Why this architecture

- **Poetry** ensures deterministic dependency management and lockfile reproducibility.
- **Scikit-learn + XGBoost** provides a strong baseline + high-performance gradient boosting for imbalanced tabular data.
- **MLflow** tracks experiments, parameters, metrics, and model artifacts for governance and auditability.
- **Cost-based thresholding** aligns model decisions with business impact instead of using the default `0.5` threshold.

## Project structure

```text
.
├── main.py
├── pyproject.toml
├── README.md
├── src/
│   └── fraud_detector/
│       ├── __init__.py
│       ├── config.py
│       ├── data.py
│       ├── metrics.py
│       ├── modeling.py
│       └── train.py
└── tests/
    ├── test_data.py
    ├── test_metrics.py
    └── test_modeling.py
```

## Workflow

1. Load and clean dataset (`Amount` uses `log1p` transformation).
2. Perform stratified train/validation/test split.
3. Train candidate models (`Logistic Regression`, `XGBoost`).
4. Optimize threshold on validation set with business cost:
   - $\text{Cost} = FN \cdot C_{FN} + FP \cdot C_{FP}$
5. Select the model with the lowest validation expected cost.
6. Evaluate on test split with fixed threshold.
7. Log metrics, params, and model to MLflow.
8. Persist artifacts under `artifacts/`.

## Metrics strategy

- **Primary ranking metric**: `PR-AUC` (better for rare positive class).
- **Secondary metrics**: `ROC-AUC`, `Precision`, `Recall`, `F1`.
- **Business metric**: `Expected Cost` using configurable false-negative and false-positive costs.

## Quick start

```zsh
poetry install
poetry run python main.py
```

## Run training with custom business costs

```zsh
poetry run python main.py --false-negative-cost 20 --false-positive-cost 1
```

## Run tests

```zsh
poetry run pytest
```

## MLflow UI

```zsh
poetry run mlflow ui
```

Open `http://127.0.0.1:5000` in your browser.

## macOS note for XGBoost

XGBoost requires OpenMP runtime on macOS.

```zsh
brew install libomp
```

If OpenMP is not available, training still runs with the logistic baseline model.

## Notes for production hardening

- Add temporal split by transaction timestamp when available.
- Add feature and prediction drift monitoring (e.g., PSI).
- Add model calibration checks for probability reliability.
- Add CI pipeline for tests, linting, and reproducible training runs.
