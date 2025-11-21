"""
Builders for the baseline classifiers.

Each function returns a fresh, unfit estimator. Keeping construction
here makes it easy to swap parameters without touching the views, and
also makes the training pipeline trivial to unit test.
"""
from __future__ import annotations

from typing import Optional

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from ui.optional_libs import LIGHTGBM_AVAILABLE, XGBOOST_AVAILABLE, lgb, xgb

def make_logistic(class_weight: Optional[dict] = None) -> LogisticRegression:
    return LogisticRegression(
        max_iter=500,
        random_state=42,
        n_jobs=-1,
        class_weight=class_weight,
        C=0.1,
        solver="lbfgs",
    )

def make_decision_tree(class_weight: Optional[dict] = None) -> DecisionTreeClassifier:
    return DecisionTreeClassifier(
        max_depth=10,
        min_samples_split=50,
        min_samples_leaf=20,
        class_weight=class_weight,
        random_state=42,
    )

def make_random_forest(class_weight: Optional[dict] = None) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_split=50,
        min_samples_leaf=20,
        class_weight=class_weight,
        random_state=42,
        n_jobs=-1,
    )

def make_xgboost(scale_pos_weight: float = 1.0):
    if not XGBOOST_AVAILABLE:
        return None
    return xgb.XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        n_jobs=-1,
        eval_metric="logloss",
    )

def make_lightgbm(scale_pos_weight: float = 1.0):
    if not LIGHTGBM_AVAILABLE:
        return None
    return lgb.LGBMClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
