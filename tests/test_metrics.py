import unittest

import numpy as np

from fraud_detector.metrics import expected_cost, optimize_threshold_by_cost


class TestMetrics(unittest.TestCase):
    def test_expected_cost(self):
        y_true = np.array([1, 1, 0, 0])
        y_pred = np.array([0, 1, 1, 0])

        cost = expected_cost(
            y_true=y_true,
            y_pred=y_pred,
            false_negative_cost=10,
            false_positive_cost=2,
        )

        self.assertEqual(cost, 12.0)

    def test_optimize_threshold_by_cost(self):
        y_true = np.array([1, 1, 0, 0])
        y_score = np.array([0.9, 0.8, 0.4, 0.3])

        threshold, cost = optimize_threshold_by_cost(
            y_true=y_true,
            y_score=y_score,
            false_negative_cost=10,
            false_positive_cost=1,
            num_thresholds=50,
        )

        self.assertGreaterEqual(threshold, 0.3)
        self.assertLessEqual(threshold, 0.8)
        self.assertEqual(cost, 0.0)


if __name__ == "__main__":
    unittest.main()
