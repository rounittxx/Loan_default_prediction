"""Lightweight scoring helpers shared across views and the API."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

@dataclass
class Scores:
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: Optional[float] = None

    def as_dict(self) -> dict[str, float]:
        d = {
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
        }
        if self.roc_auc is not None:
            d["roc_auc"] = self.roc_auc
        return d

def score_predictions(
    y_true: np.ndarray, y_pred: np.ndarray, y_proba: Optional[np.ndarray] = None
) -> Scores:
    """Standard classifier metrics with sensible zero-division handling."""
    return Scores(
        accuracy=accuracy_score(y_true, y_pred),
        precision=precision_score(y_true, y_pred, zero_division=0),
        recall=recall_score(y_true, y_pred, zero_division=0),
        f1=f1_score(y_true, y_pred, zero_division=0),
        roc_auc=roc_auc_score(y_true, y_proba) if y_proba is not None else None,
    )

def risk_band(probability: float) -> str:
    """Map a default probability to one of three buckets."""
    if probability < 0.3:
        return "Low"
    if probability < 0.7:
        return "Medium"
    return "High"

def confusion_frame(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Plain confusion matrix — kept here so views don't need to import sklearn directly."""
    return confusion_matrix(y_true, y_pred)
