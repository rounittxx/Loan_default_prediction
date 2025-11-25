"""
Orchestration around training the baseline models.

The pipeline is split into three steps so each piece is easy to test:
  prepare_training_data -> resample_if_balanced -> train_baselines

The function returns a dict keyed by model name, each with the fitted
estimator and its predictions on the held-out test set.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from ml.scoring import Scores, score_predictions
from ml.trainers import (
    make_decision_tree,
    make_lightgbm,
    make_logistic,
    make_random_forest,
    make_xgboost,
)
from ui.optional_libs import IMBLEARN_AVAILABLE, SMOTE

@dataclass
class TrainedModel:
    name: str
    model: Any
    y_pred: np.ndarray
    y_proba: np.ndarray
    scores: Scores
    used_scaled_features: bool = False

@dataclass
class PipelineResult:
    splits: Dict[str, Any]
    scaler: StandardScaler
    class_weight: Optional[dict]
    models: Dict[str, TrainedModel] = field(default_factory=dict)

def prepare_training_data(
    df_model: pd.DataFrame, target_col: str = "TARGET", test_size: float = 0.2
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    if target_col not in df_model.columns:
        raise ValueError(f"{target_col} column missing — can't train without labels.")
    X = df_model.drop(columns=[target_col, "SK_ID_CURR"], errors="ignore")
    y = df_model[target_col]
    return train_test_split(X, y, test_size=test_size, random_state=42, stratify=y)

def resample_if_balanced(X_train: pd.DataFrame, y_train: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
    """Apply SMOTE if imblearn is installed, otherwise pass through unchanged."""
    if not IMBLEARN_AVAILABLE or SMOTE is None:
        return X_train, y_train
    smote = SMOTE(random_state=42, n_jobs=-1)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    return X_resampled, y_resampled

def _scale(X_train: pd.DataFrame, X_test: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, StandardScaler]:
    scaler = StandardScaler()
    return scaler.fit_transform(X_train), scaler.transform(X_test), scaler

def _compute_class_weight(y: pd.Series) -> dict:
    classes = np.unique(y)
    weights = compute_class_weight("balanced", classes=classes, y=y)
    return dict(zip(classes, weights))

def _scale_pos_weight(y: pd.Series) -> float:
    pos = (y == 1).sum()
    return ((y == 0).sum() / pos) if pos else 1.0

def _fit_predict(model, X_train, y_train, X_test) -> Tuple[Any, np.ndarray, np.ndarray]:
    model.fit(X_train, y_train)
    return model, model.predict(X_test), model.predict_proba(X_test)[:, 1]

def train_baselines(
    df_model: pd.DataFrame, *, use_smote: bool = True, use_class_weights: bool = True
) -> PipelineResult:
    """Run the standard training sweep and return a result bundle."""
    X_train, X_test, y_train, y_test = prepare_training_data(df_model)

    if use_smote:
        X_train, y_train = resample_if_balanced(X_train, y_train)

    X_train_scaled, X_test_scaled, scaler = _scale(X_train, X_test)
    cw = _compute_class_weight(y_train) if use_class_weights else None
    spw = _scale_pos_weight(y_train) if use_class_weights else 1.0

    result = PipelineResult(
        splits={
            "X_train": X_train, "X_test": X_test,
            "X_train_scaled": X_train_scaled, "X_test_scaled": X_test_scaled,
            "y_train": y_train, "y_test": y_test,
        },
        scaler=scaler,
        class_weight=cw,
    )

    plan = [
        ("Logistic Regression", make_logistic(cw), True),
        ("Decision Tree", make_decision_tree(cw), False),
        ("Random Forest", make_random_forest(cw), False),
        ("XGBoost", make_xgboost(spw), False),
        ("LightGBM", make_lightgbm(spw), False),
    ]

    for name, estimator, scaled in plan:
        if estimator is None:
            continue
        train_X = X_train_scaled if scaled else X_train
        test_X = X_test_scaled if scaled else X_test
        fitted, y_pred, y_proba = _fit_predict(estimator, train_X, y_train, test_X)
        result.models[name] = TrainedModel(
            name=name,
            model=fitted,
            y_pred=y_pred,
            y_proba=y_proba,
            scores=score_predictions(y_test, y_pred, y_proba),
            used_scaled_features=scaled,
        )

    return result
