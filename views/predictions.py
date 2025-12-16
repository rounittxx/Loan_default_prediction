"""Single-applicant prediction page."""
from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ml.scoring import risk_band
from ui.widgets import warn_models_not_trained

def _input_form() -> dict:
    """Three-column form. Defaults are the rough median applicant."""
    left, mid, right = st.columns(3)

    with left:
        amt_income = st.number_input("Total Income", min_value=0.0, value=200_000.0)
        amt_credit = st.number_input("Credit Amount", min_value=0.0, value=400_000.0)
        amt_annuity = st.number_input("Annuity Amount", min_value=0.0, value=25_000.0)
        cnt_children = st.number_input("Number of Children", min_value=0, max_value=10, value=0)

    with mid:
        ext2 = st.slider("External Source 2", 0.0, 1.0, 0.5, 0.01)
        ext3 = st.slider("External Source 3", 0.0, 1.0, 0.5, 0.01)
        age = st.slider("Age", 18, 100, 35)
        employ_years = st.slider("Years of Employment", 0.0, 50.0, 5.0, 0.1)

    with right:

        st.selectbox("Gender", ["M", "F"])
        st.selectbox("Education Type", ["Higher education", "Secondary / secondary special",
                                         "Incomplete higher", "Lower secondary", "Academic degree"])
        st.selectbox("Family Status", ["Single / not married", "Married", "Civil marriage",
                                        "Separated", "Widow", "Unknown"])
        st.selectbox("Own Car", ["Y", "N"])

    return {
        "AMT_INCOME_TOTAL": amt_income,
        "AMT_CREDIT": amt_credit,
        "AMT_ANNUITY": amt_annuity,
        "CNT_CHILDREN": cnt_children,
        "EXT_SOURCE_2": ext2,
        "EXT_SOURCE_3": ext3,
        "AGE": age,
        "EMPLOY_YEARS": employ_years,
    }

def _build_input_row(values: dict) -> Tuple[pd.DataFrame, np.ndarray]:
    """Use the first training row as a template, override the user-supplied values, return scaled matrix."""
    template = st.session_state["X_train"].iloc[0:1].copy()
    for col, value in values.items():
        if col in template.columns:
            template[col] = value

    if {"AMT_CREDIT", "AMT_INCOME_TOTAL"}.issubset(template.columns) and "CREDIT_INCOME_RATIO" in template.columns:
        template["CREDIT_INCOME_RATIO"] = template["AMT_CREDIT"] / template["AMT_INCOME_TOTAL"].replace({0: np.nan})
    if {"AMT_ANNUITY", "AMT_INCOME_TOTAL"}.issubset(template.columns) and "ANNUITY_INCOME_RATIO" in template.columns:
        template["ANNUITY_INCOME_RATIO"] = template["AMT_ANNUITY"] / template["AMT_INCOME_TOTAL"].replace({0: np.nan})

    scaler = st.session_state["scaler"]
    return template, scaler.transform(template)

def _gauge(probability: float) -> go.Figure:
    bar_color = "#ef4444" if probability > 0.5 else "#10b981"
    return go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=probability * 100,
        domain={"x": [0, 1], "y": [0, 1]},
        title={"text": "Default Risk (%)"},
        delta={"reference": 50},
        gauge={
            "axis": {"range": [None, 100]},
            "bar": {"color": bar_color},
            "steps": [
                {"range": [0, 30], "color": "lightgreen"},
                {"range": [30, 70], "color": "yellow"},
                {"range": [70, 100], "color": "lightcoral"},
            ],
            "threshold": {"line": {"color": "red", "width": 4}, "thickness": 0.75, "value": 50},
        },
    )).update_layout(height=300)

def render(df_model: pd.DataFrame) -> None:
    st.header("Make a Prediction")
    if "log_model" not in st.session_state:
        warn_models_not_trained()
        return

    st.subheader("Applicant Details")
    values = _input_form()

    if not st.button("Predict Default Risk", type="primary"):
        return

    try:
        _, scaled = _build_input_row(values)
        probability = float(st.session_state["log_model"].predict_proba(scaled)[0, 1])
    except Exception as exc:
        st.error(f"Couldn't generate a prediction: {exc}")
        st.exception(exc)
        return

    band = risk_band(probability)
    cols = st.columns(2)
    cols[0].metric("Default Probability", f"{probability:.2%}")
    cols[1].metric("Risk Level", band)

    st.subheader("Visualization")
    left, right = st.columns([2, 1])
    with left:
        st.plotly_chart(_gauge(probability))
    with right:
        color = "#ef4444" if probability > 0.5 else "#10b981"
        st.markdown(
            f"""
            <div style="padding: 1.5rem; border: 2px solid {color}; border-radius: 8px; text-align: center;">
              <h3 style="color: {color}; margin: 0.5rem 0;">{band} Risk</h3>
              <p style="color: #666; margin: 0;">Probability: {probability:.1%}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
