"""Helpers for turning a cleaned frame into train/test arrays."""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DROP_COLS = ("SK_ID_CURR",)

def split_features_target(
    df_model: pd.DataFrame,
    target_col: str = "TARGET",
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified train/test split, dropping ID columns automatically."""
    drop = [c for c in DROP_COLS if c in df_model.columns]
    X = df_model.drop(columns=drop + [target_col])
    y = df_model[target_col]
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)

def scale_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    scaler: Optional[StandardScaler] = None,
) -> Tuple[np.ndarray, np.ndarray, StandardScaler]:
    """Fit a StandardScaler on train and transform both halves."""
    scaler = scaler or StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler
