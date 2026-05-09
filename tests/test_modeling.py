import unittest

import numpy as np
import pandas as pd

from fraud_detector.modeling import build_logistic_pipeline, evaluate_model


class TestModeling(unittest.TestCase):
    def test_logistic_pipeline_training(self):
        rng = np.random.default_rng(42)
        X = pd.DataFrame(
            {
                "f1": rng.normal(size=200),
                "f2": rng.normal(size=200),
                "f3": rng.normal(size=200),
            }
        )
        y = pd.Series((X["f1"] + X["f2"] * 0.2 > 0.5).astype(int))

        model = build_logistic_pipeline(random_state=42)
        model.fit(X.iloc[:150], y.iloc[:150])

        evaluation = evaluate_model(
            model=model,
            model_name="logistic_regression",
            X_val=X.iloc[150:],
            y_val=y.iloc[150:],
            false_negative_cost=10,
            false_positive_cost=1,
        )

        self.assertIn("pr_auc", evaluation.metrics)
        self.assertIn("expected_cost", evaluation.metrics)
        self.assertGreaterEqual(evaluation.threshold, 0.0)
        self.assertLessEqual(evaluation.threshold, 1.0)


if __name__ == "__main__":
    unittest.main()
