"""Sanity checks around sklearn-driven training paths used by the app."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture
def synthetic_split():
    rng = np.random.default_rng(42)
    X = rng.standard_normal((600, 8))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "X_train_scaled": scaler.fit_transform(X_train),
        "X_test_scaled": scaler.transform(X_test),
    }


def test_logistic_pipeline_beats_random(synthetic_split):
    model = LogisticRegression(random_state=42, max_iter=200)
    model.fit(synthetic_split["X_train_scaled"], synthetic_split["y_train"])
    proba = model.predict_proba(synthetic_split["X_test_scaled"])[:, 1]
    assert roc_auc_score(synthetic_split["y_test"], proba) > 0.7


def test_predictions_are_deterministic(synthetic_split):
    model = LogisticRegression(random_state=42, max_iter=200)
    model.fit(synthetic_split["X_train_scaled"], synthetic_split["y_train"])
    first = model.predict(synthetic_split["X_test_scaled"][:10])
    second = model.predict(synthetic_split["X_test_scaled"][:10])
    assert np.array_equal(first, second)


def test_class_weight_balanced_handles_imbalance():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((800, 6))
    y = (rng.random(800) > 0.9).astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=0, stratify=y
    )
    model = LogisticRegression(random_state=0, max_iter=200, class_weight="balanced")
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    assert len(proba) == len(y_test)
    assert proba.min() >= 0 and proba.max() <= 1


@pytest.mark.parametrize(
    "factory",
    [
        lambda: LogisticRegression(random_state=42, max_iter=200),
        lambda: DecisionTreeClassifier(random_state=42, max_depth=5),
        lambda: RandomForestClassifier(n_estimators=20, random_state=42, n_jobs=1),
    ],
)
def test_each_model_outperforms_random(synthetic_split, factory):
    model = factory()
    use_scaled = isinstance(model, LogisticRegression)
    X_train = synthetic_split["X_train_scaled"] if use_scaled else synthetic_split["X_train"]
    X_test = synthetic_split["X_test_scaled"] if use_scaled else synthetic_split["X_test"]
    model.fit(X_train, synthetic_split["y_train"])
    proba = model.predict_proba(X_test)[:, 1]
    pred = model.predict(X_test)
    assert roc_auc_score(synthetic_split["y_test"], proba) > 0.5
    assert accuracy_score(synthetic_split["y_test"], pred) > 0.5
