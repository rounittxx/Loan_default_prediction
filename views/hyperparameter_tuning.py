"""Hyperparameter tuning — wraps Grid/Randomized search around the four main models."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

from ml.scoring import score_predictions
from ui.optional_libs import LIGHTGBM_AVAILABLE, XGBOOST_AVAILABLE, lgb, xgb
from ui.widgets import warn_models_not_trained

@dataclass
class _SearchPlan:
    """Inputs needed to run one search and render the results."""

    title: str
    estimator: Any
    param_grid: dict[str, list]
    use_scaled: bool
    session_key: str
    search_cls: Callable = RandomizedSearchCV
    search_kwargs: dict[str, Any] | None = None

def _run_search(plan: _SearchPlan) -> None:
    X_train = st.session_state["X_train_scaled" if plan.use_scaled else "X_train"]
    X_test = st.session_state["X_test_scaled" if plan.use_scaled else "X_test"]
    y_train = st.session_state["y_train"]
    y_test = st.session_state["y_test"]

    extra = plan.search_kwargs or {}
    search = plan.search_cls(
        plan.estimator, plan.param_grid, cv=3, scoring="roc_auc", n_jobs=-1, **extra
    )
    with st.spinner(f"Tuning {plan.title}... this can take a few minutes."):
        search.fit(X_train, y_train)

    st.success(f"{plan.title} tuning complete.")
    st.subheader("Best parameters")
    st.json(search.best_params_)
    st.metric("Best CV ROC-AUC", f"{search.best_score_:.4f}")

    best = search.best_estimator_
    y_pred = best.predict(X_test)
    y_proba = best.predict_proba(X_test)[:, 1]
    scores = score_predictions(y_test, y_pred, y_proba)

    cols = st.columns(5)
    cols[0].metric("ROC-AUC", f"{scores.roc_auc:.4f}")
    cols[1].metric("Accuracy", f"{scores.accuracy:.4f}")
    cols[2].metric("Precision", f"{scores.precision:.4f}")
    cols[3].metric("Recall", f"{scores.recall:.4f}")
    cols[4].metric("F1", f"{scores.f1:.4f}")

    st.session_state[plan.session_key] = best
    st.session_state[f"{plan.session_key}_params"] = search.best_params_

def _logistic_form() -> _SearchPlan | None:
    st.subheader("Logistic Regression")
    col1, col2 = st.columns(2)
    with col1:
        Cs = st.multiselect("C (inverse regularization)",
                            [0.001, 0.01, 0.1, 1.0, 10.0, 100.0], default=[0.1, 1.0, 10.0])
    with col2:
        max_iter = st.slider("max_iter", 100, 1000, 200, 50)
    if not st.button("Run Grid Search", type="primary"):
        return None
    return _SearchPlan(
        title="Logistic Regression",
        estimator=LogisticRegression(random_state=42, n_jobs=-1),
        param_grid={"C": Cs, "max_iter": [max_iter]},
        use_scaled=True,
        session_key="tuned_log_model",
        search_cls=GridSearchCV,
    )

def _rf_form() -> _SearchPlan | None:
    st.subheader("Random Forest")
    col1, col2, col3 = st.columns(3)
    with col1:
        n_estimators = st.multiselect("n_estimators", [50, 100, 200, 300], default=[100, 200])
    with col2:
        max_depth = st.multiselect("max_depth", [5, 10, 15, 20, None], default=[10, 15])
    with col3:
        min_samples_split = st.multiselect("min_samples_split", [2, 5, 10], default=[2, 5])
    if not st.button("Run Random Search", type="primary"):
        return None
    return _SearchPlan(
        title="Random Forest",
        estimator=RandomForestClassifier(random_state=42, n_jobs=-1),
        param_grid={"n_estimators": n_estimators, "max_depth": max_depth,
                    "min_samples_split": min_samples_split},
        use_scaled=False,
        session_key="tuned_rf_model",
        search_kwargs={"n_iter": 10, "random_state": 42},
    )

def _boosted_form(title: str, estimator_factory, session_key: str) -> _SearchPlan | None:
    st.subheader(title)
    col1, col2, col3 = st.columns(3)
    with col1:
        n_estimators = st.multiselect("n_estimators", [50, 100, 200], default=[100, 200])
    with col2:
        max_depth = st.multiselect("max_depth", [3, 5, 7], default=[3, 5])
    with col3:
        learning_rate = st.multiselect("learning_rate", [0.01, 0.1, 0.3], default=[0.1, 0.3])
    if not st.button("Run Random Search", type="primary"):
        return None
    return _SearchPlan(
        title=title,
        estimator=estimator_factory(),
        param_grid={"n_estimators": n_estimators, "max_depth": max_depth,
                    "learning_rate": learning_rate},
        use_scaled=False,
        session_key=session_key,
        search_kwargs={"n_iter": 10, "random_state": 42},
    )

def render(df_model: pd.DataFrame) -> None:
    st.header("Hyperparameter Tuning")
    st.info("Optimize model hyperparameters to squeeze out a bit more ROC-AUC. Search can take minutes.")

    if "X_train" not in st.session_state:
        warn_models_not_trained()
        return

    model_type = st.selectbox("Model", ["Logistic Regression", "Random Forest", "XGBoost", "LightGBM"])

    if model_type == "Logistic Regression":
        plan = _logistic_form()
    elif model_type == "Random Forest":
        plan = _rf_form()
    elif model_type == "XGBoost":
        if not XGBOOST_AVAILABLE:
            st.warning("XGBoost isn't installed. `pip install xgboost` to enable.")
            return
        plan = _boosted_form("XGBoost",
                             lambda: xgb.XGBClassifier(random_state=42, n_jobs=-1, eval_metric="logloss"),
                             "tuned_xgb_model")
    else:
        if not LIGHTGBM_AVAILABLE:
            st.warning("LightGBM isn't installed. `pip install lightgbm` to enable.")
            return
        plan = _boosted_form("LightGBM",
                             lambda: lgb.LGBMClassifier(random_state=42, n_jobs=-1, verbose=-1),
                             "tuned_lgb_model")

    if plan is not None:
        _run_search(plan)
