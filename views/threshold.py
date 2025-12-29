"""Threshold optimization — sweep cutoffs for precision/recall tradeoffs."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ml.scoring import confusion_frame, score_predictions
from ui.widgets import warn_models_not_trained

def _sweep_metrics(y_test, y_proba, thresholds: np.ndarray) -> pd.DataFrame:
    rows = []
    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        scores = score_predictions(y_test, y_pred)
        rows.append({
            "Threshold": t,
            "Precision": scores.precision,
            "Recall": scores.recall,
            "F1": scores.f1,
            "Accuracy": scores.accuracy,
        })
    return pd.DataFrame(rows)

def _sweep_chart(df: pd.DataFrame) -> go.Figure:
    palette = {"Precision": "#10b981", "Recall": "#ef4444", "F1": "#667eea", "Accuracy": "#f59e0b"}
    fig = go.Figure()
    for metric, color in palette.items():
        fig.add_trace(go.Scatter(
            x=df["Threshold"], y=df[metric], mode="lines", name=metric,
            line=dict(color=color, width=3, dash="dash" if metric == "Accuracy" else "solid"),
        ))
    fig.update_layout(
        title="Metrics vs Classification Threshold",
        xaxis_title="Threshold", yaxis_title="Score",
        height=500, hovermode="x unified",
    )
    return fig

def _confusion_at(y_test, y_proba, t: float) -> go.Figure:
    cm = confusion_frame(y_test, (y_proba >= t).astype(int))
    return px.imshow(
        cm,
        labels={"x": "Predicted", "y": "Actual", "color": "Count"},
        x=["Non-Default", "Default"], y=["Non-Default", "Default"],
        color_continuous_scale="Blues", text_auto=True, aspect="auto",
        title=f"Confusion Matrix (threshold = {t:.2f})",
    ).update_layout(height=400)

def render(df_model: pd.DataFrame) -> None:
    st.header("Threshold Optimization")
    if "log_model" not in st.session_state:
        warn_models_not_trained()
        return

    st.caption("Move the threshold to trade precision against recall — pick what matches your business cost.")

    y_test = st.session_state["y_test"]
    y_proba = st.session_state["y_proba_log"]

    sweep = _sweep_metrics(y_test, y_proba, np.arange(0.1, 0.9, 0.05))
    st.plotly_chart(_sweep_chart(sweep))

    st.subheader("Try a threshold")
    t = st.slider("Threshold", 0.0, 1.0, 0.5, 0.01)
    y_pred = (y_proba >= t).astype(int)
    scores = score_predictions(y_test, y_pred)

    cols = st.columns(4)
    cols[0].metric("Precision", f"{scores.precision:.4f}")
    cols[1].metric("Recall", f"{scores.recall:.4f}")
    cols[2].metric("F1 Score", f"{scores.f1:.4f}")
    cols[3].metric("Accuracy", f"{scores.accuracy:.4f}")

    st.plotly_chart(_confusion_at(y_test, y_proba, t))

    optimal = sweep.loc[sweep["F1"].idxmax(), "Threshold"]
    st.success(f"Optimal threshold by F1: {optimal:.3f}")
