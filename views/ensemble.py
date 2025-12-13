"""Ensemble methods — voting, stacking, and blended-probability options."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.scoring import score_predictions
from ui.optional_libs import XGBOOST_AVAILABLE, xgb
from ui.widgets import warn_models_not_trained

@dataclass(frozen=True)
class _ModelHandle:
    """A trained model in session state plus the X matrix it expects at inference."""

    key: str
    proba_key: str
    label: str
    needs_scaled: bool
    default_weight: float

_HANDLES = (
    _ModelHandle("log_model", "y_proba_log", "Logistic Regression", True, 0.3),
    _ModelHandle("tree_model", "y_proba_tree", "Decision Tree", False, 0.2),
    _ModelHandle("rf_model", "y_proba_rf", "Random Forest", False, 0.2),
    _ModelHandle("xgb_model", "y_proba_xgb", "XGBoost", False, 0.2),
    _ModelHandle("lgb_model", "y_proba_lgb", "LightGBM", False, 0.1),
)

def _trained() -> list[_ModelHandle]:
    return [h for h in _HANDLES if h.key in st.session_state]

def _proba_for(handle: _ModelHandle) -> np.ndarray:
    model = st.session_state[handle.key]
    X_test = st.session_state["X_test_scaled" if handle.needs_scaled else "X_test"]
    return model.predict_proba(X_test)[:, 1]

def _metric_row(scores) -> None:
    cols = st.columns(5)
    cols[0].metric("Accuracy", f"{scores.accuracy:.4f}")
    cols[1].metric("Precision", f"{scores.precision:.4f}")
    cols[2].metric("Recall", f"{scores.recall:.4f}")
    cols[3].metric("F1", f"{scores.f1:.4f}")
    cols[4].metric("ROC-AUC", f"{scores.roc_auc:.4f}" if scores.roc_auc is not None else "—")

def _voting_tab(handles: list[_ModelHandle]) -> None:
    st.subheader("Voting")
    st.write("Combine predictions across the trained models. Soft voting averages probabilities.")
    voting_type = st.selectbox("Voting type", ["soft", "hard"])
    use_weights = st.checkbox("Use default weights", value=False)

    if not st.button("Run Voting", type="primary"):
        return

    y_test = st.session_state["y_test"]
    weights = np.array([h.default_weight if use_weights else 1.0 for h in handles])
    weights = weights / weights.sum()

    if voting_type == "soft":
        probas = np.vstack([_proba_for(h) for h in handles])
        y_proba = (weights[:, None] * probas).sum(axis=0)
        y_pred = (y_proba >= 0.5).astype(int)
    else:
        preds = np.vstack([
            st.session_state[h.key].predict(
                st.session_state["X_test_scaled" if h.needs_scaled else "X_test"]
            )
            for h in handles
        ])
        weighted = (weights[:, None] * preds).sum(axis=0)
        y_pred = (weighted >= 0.5).astype(int)
        y_proba = None

    _metric_row(score_predictions(y_test, y_pred, y_proba))
    st.session_state["voting_ensemble"] = {"y_pred": y_pred, "y_proba": y_proba}
    st.success("Voting ensemble scored.")

def _stacking_tab() -> None:
    st.subheader("Stacking")
    st.write("Fit a meta-learner on top of cross-validated base predictions.")
    meta_choice = st.selectbox("Meta-learner", ["Logistic Regression", "Random Forest"])
    if not st.button("Run Stacking", type="primary"):
        return

    base = [
        ("logistic", Pipeline([("scaler", StandardScaler()),
                               ("model", LogisticRegression(max_iter=200, random_state=42, n_jobs=-1))])),
        ("rf", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)),
    ]
    if XGBOOST_AVAILABLE:
        base.append(("xgb", xgb.XGBClassifier(
            n_estimators=100, random_state=42, n_jobs=-1, eval_metric="logloss")))

    meta = (LogisticRegression(random_state=42, n_jobs=-1) if meta_choice == "Logistic Regression"
            else RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1))

    stack = StackingClassifier(estimators=base, final_estimator=meta, cv=3, n_jobs=-1)
    with st.spinner("Fitting stacking classifier..."):
        stack.fit(st.session_state["X_train"], st.session_state["y_train"])

    y_test = st.session_state["y_test"]
    X_test = st.session_state["X_test"]
    y_pred = stack.predict(X_test)
    y_proba = stack.predict_proba(X_test)[:, 1]

    _metric_row(score_predictions(y_test, y_pred, y_proba))
    st.session_state["stacking_ensemble"] = {
        "meta_learner": meta_choice, "model": stack, "y_pred": y_pred, "y_proba": y_proba,
    }
    st.success("Stacking ensemble fit.")

def _blending_tab(handles: list[_ModelHandle]) -> None:
    st.subheader("Blending")
    st.write("Weighted average of cached test probabilities — fastest of the three.")

    sliders: list[float] = []
    cols = st.columns(min(len(handles), 4))
    for i, h in enumerate(handles):
        with cols[i % len(cols)]:
            sliders.append(st.slider(h.label, 0.0, 1.0, h.default_weight, 0.05))

    if sum(sliders) == 0:
        st.warning("Set at least one weight above zero.")
        return

    if not st.button("Blend", type="primary"):
        return

    y_test = st.session_state["y_test"]
    weights = np.array(sliders) / sum(sliders)
    probas = np.vstack([st.session_state[h.proba_key] for h in handles])
    y_proba = (weights[:, None] * probas).sum(axis=0)
    y_pred = (y_proba >= 0.5).astype(int)
    _metric_row(score_predictions(y_test, y_pred, y_proba))

    st.session_state["blended_ensemble"] = {"y_pred": y_pred, "y_proba": y_proba,
                                            "weights": dict(zip([h.label for h in handles], weights))}
    _weight_sweep(handles, y_test)

def _weight_sweep(handles: list[_ModelHandle], y_test) -> None:
    """Show how AUC moves as we shift weight between the first two models."""
    if len(handles) < 2:
        return
    st.subheader("Weight sweep — first two models")
    p0 = st.session_state[handles[0].proba_key]
    p1 = st.session_state[handles[1].proba_key]

    grid = np.linspace(0, 1, 21)
    aucs = []
    from sklearn.metrics import roc_auc_score
    for w in grid:
        aucs.append(roc_auc_score(y_test, w * p0 + (1 - w) * p1))

    fig = go.Figure(go.Scatter(x=grid, y=aucs, mode="lines+markers",
                               line=dict(color="#667eea", width=3)))
    fig.update_layout(title=f"AUC vs {handles[0].label} weight",
                      xaxis_title=f"{handles[0].label} weight",
                      yaxis_title="ROC-AUC", height=400)
    st.plotly_chart(fig)

def render(df_model: pd.DataFrame) -> None:
    st.header("Ensemble Methods")
    if "log_model" not in st.session_state:
        warn_models_not_trained()
        return

    handles = _trained()
    if len(handles) < 2:
        st.warning("Need at least 2 trained models. Train more on the Model Training page.")
        return

    tabs = st.tabs(["Voting", "Stacking", "Blending"])
    with tabs[0]:
        _voting_tab(handles)
    with tabs[1]:
        _stacking_tab()
    with tabs[2]:
        _blending_tab(handles)
