import unittest

import pandas as pd

from fraud_detector.data import split_dataset


class TestDataSplit(unittest.TestCase):
    def test_split_shapes_and_target(self):
        rows = 1000
        df = pd.DataFrame(
            {
                "Amount": [10.0] * rows,
                "V1": list(range(rows)),
                "Class": [0] * 980 + [1] * 20,
            }
        )

        X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(
            df=df,
            target_column="Class",
            test_size=0.2,
            validation_size=0.2,
            random_state=42,
        )

        self.assertEqual(len(X_train) + len(X_val) + len(X_test), rows)
        self.assertEqual(len(y_train) + len(y_val) + len(y_test), rows)
        self.assertNotIn("Class", X_train.columns)


if __name__ == "__main__":
    unittest.main()
