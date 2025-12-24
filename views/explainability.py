"""Explainability page — coefficients, SHAP, partial dependence."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ui.optional_libs import SHAP_AVAILABLE, shap
from ui.widgets import warn_models_not_trained

def _coefficient_chart(coefs: pd.DataFrame, *, ascending_n: int, title: str, scale: str):
    fig = px.bar(
        coefs,
        x="Coefficient", y="Feature", orientation="h",
        title=title,
        color="Coefficient", color_continuous_scale=scale,
    )
    return fig.update_layout(height=500, yaxis={"categoryorder": "total ascending"})

def _coefficients_tab() -> None:
    st.subheader("Logistic Regression coefficients")
    model = st.session_state["log_model"]
    X_train = st.session_state["X_train"]
    coefs = pd.DataFrame({
        "Feature": X_train.columns,
        "Coefficient": model.coef_[0],
        "Abs_Coefficient": np.abs(model.coef_[0]),
    }).sort_values("Abs_Coefficient", ascending=False)

    left, right = st.columns(2)
    with left:
        st.plotly_chart(_coefficient_chart(
            coefs.nlargest(10, "Coefficient"),
            ascending_n=10, title="Top 10 default-pushing features", scale="Reds",
        ))
    with right:
        st.plotly_chart(_coefficient_chart(
            coefs.nsmallest(10, "Coefficient"),
            ascending_n=10, title="Top 10 default-protecting features", scale="Greens",
        ))

    st.dataframe(coefs.head(20))

def _shap_tab() -> None:
    st.subheader("SHAP values")
    if not SHAP_AVAILABLE:
        st.warning("SHAP isn't installed in this environment. `pip install shap` to enable.")
        return
    try:
        model = st.session_state["log_model"]
        X_train = st.session_state["X_train"]
        X_test = st.session_state["X_test"]
        sample_n = min(100, len(X_test))
        X_sample = X_test[:sample_n]

        explainer = shap.LinearExplainer(model, X_train[:1000])
        shap_values = explainer.shap_values(X_sample)

        fig, _ = plt.subplots(figsize=(10, 8))
        shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False)
        st.pyplot(fig)

        st.subheader("Single-prediction breakdown")
        idx = st.slider("Pick a row", 0, sample_n - 1, 0)
        fig, _ = plt.subplots(figsize=(10, 6))
        shap.waterfall_plot(
            shap.Explanation(
                values=shap_values[idx],
                base_values=explainer.expected_value,
                data=X_sample.iloc[idx],
                feature_names=X_sample.columns,
            ),
            show=False,
        )
        st.pyplot(fig)
    except Exception as exc:
        st.error(f"SHAP computation failed: {exc}")

def _partial_dependence_tab() -> None:
    st.subheader("Partial dependence")
    st.caption("Marginal effect of one feature on the predicted probability, holding the rest fixed.")

    model = st.session_state["log_model"]
    X_train = st.session_state["X_train"]
    scaler = st.session_state["scaler"]

    feature = st.selectbox("Feature", X_train.columns[:20])
    sample = X_train.sample(n=min(1000, len(X_train)), random_state=42)
    grid = np.linspace(sample[feature].min(), sample[feature].max(), 50)

    avg_probs = []
    for v in grid:
        scratch = sample.copy()
        scratch[feature] = v
        avg_probs.append(model.predict_proba(scaler.transform(scratch))[:, 1].mean())

    fig = go.Figure(go.Scatter(x=grid, y=avg_probs, mode="lines",
                               line=dict(color="#667eea", width=3), name="PDP"))
    fig.update_layout(title=f"Partial Dependence — {feature}",
                      xaxis_title=feature, yaxis_title="Average predicted probability", height=500)
    st.plotly_chart(fig)

def render(df_model: pd.DataFrame) -> None:
    st.header("Model Explainability")
    if "log_model" not in st.session_state:
        warn_models_not_trained()
        return

    tabs = st.tabs(["Feature Importance", "SHAP Values", "Partial Dependence"])
    with tabs[0]:
        _coefficients_tab()
    with tabs[1]:
        _shap_tab()
    with tabs[2]:
        _partial_dependence_tab()
