from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def load_dataset(data_url: str) -> pd.DataFrame:
    return pd.read_csv(data_url)


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    clean_df = df.copy()
    if "Amount" in clean_df.columns:
        clean_df["Amount"] = np.log1p(clean_df["Amount"].clip(lower=0))
    return clean_df


def split_dataset(
    df: pd.DataFrame,
    target_column: str,
    test_size: float,
    validation_size: float,
    random_state: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataset.")

    X = df.drop(columns=[target_column])
    y = df[target_column]

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    validation_relative_size = validation_size / (1.0 - test_size)

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=validation_relative_size,
        stratify=y_train_full,
        random_state=random_state,
    )

    return X_train, X_val, X_test, y_train, y_val, y_test
