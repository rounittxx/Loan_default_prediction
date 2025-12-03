"""Model comparison — leaderboard, ROC curves, and feature importance."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import roc_curve

from ml.scoring import score_predictions
from ui.widgets import warn_models_not_trained
from views.model_training import SESSION_KEYS

ROC_COLORS = {
    "Logistic Regression": "#667eea",
    "Decision Tree": "#10b981",
    "Random Forest": "#f59e0b",
    "XGBoost": "#ef4444",
    "LightGBM": "#8b5cf6",
}

def _available_models(state) -> list[tuple[str, str, str]]:
    """Return [(display_name, model_key, proba_key, pred_key)] for trained models."""
    return [
        (name, *keys) for name, keys in SESSION_KEYS.items() if keys[0] in state
    ]

def _leaderboard(y_test, available) -> pd.DataFrame:
    rows = []
    for name, model_key, pred_key, proba_key in available:
        scores = score_predictions(y_test, st.session_state[pred_key], st.session_state[proba_key])
        rows.append({
            "Model": name,
            "Accuracy": scores.accuracy,
            "Precision": scores.precision,
            "Recall": scores.recall,
            "F1 Score": scores.f1,
            "ROC-AUC": scores.roc_auc,
        })
    return pd.DataFrame(rows)

def _roc_figure(y_test, available) -> go.Figure:
    fig = go.Figure()
    for name, _, _, proba_key in available:
        fpr, tpr, _ = roc_curve(y_test, st.session_state[proba_key])
        auc = score_predictions(y_test, st.session_state[name_to_pred(name)], st.session_state[proba_key]).roc_auc
        fig.add_trace(go.Scatter(
            x=fpr, y=tpr, mode="lines",
            name=f"{name} (AUC={auc:.3f})",
            line=dict(color=ROC_COLORS.get(name, "#888"), width=3),
        ))
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines", name="Random",
        line=dict(color="gray", width=2, dash="dot"),
    ))
    fig.update_layout(
        title="ROC Curve Comparison",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        height=500,
        template="plotly_white",
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
    )
    return fig

def name_to_pred(name: str) -> str:
    return SESSION_KEYS[name][1]

def _feature_importance(df_model: pd.DataFrame) -> None:
    if "tree_model" not in st.session_state:
        return
    st.subheader("Feature Importance (Decision Tree)")
    tree = st.session_state["tree_model"]
    X = df_model.drop(columns=["TARGET", "SK_ID_CURR"], errors="ignore")
    importance = pd.DataFrame({
        "Feature": X.columns,
        "Importance": tree.feature_importances_,
    }).sort_values("Importance", ascending=False)

    top = importance.head(15)
    fig = px.bar(
        top, x="Importance", y="Feature", orientation="h",
        title="Top 15 Most Important Features",
        color="Importance", color_continuous_scale="Blues",
    )
    fig.update_layout(height=600, yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig)
    st.dataframe(importance.head(20).style.background_gradient(subset=["Importance"], cmap="Blues"))

def render(df_model: pd.DataFrame) -> None:
    st.header("Model Comparison")
    if "log_model" not in st.session_state:
        warn_models_not_trained()
        return

    available = _available_models(st.session_state)
    y_test = st.session_state["y_test"]
    leaderboard = _leaderboard(y_test, available)

    st.subheader("Leaderboard")
    st.dataframe(
        leaderboard.style.highlight_max(
            axis=0, subset=["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
        )
    )

    st.subheader("ROC curves")
    st.plotly_chart(_roc_figure(y_test, available))

    st.subheader("Side-by-side metrics")
    melted = leaderboard.melt(id_vars=["Model"], var_name="Metric", value_name="Score")
    fig = px.bar(
        melted, x="Model", y="Score", color="Metric", barmode="group",
        title="Model Performance",
        color_discrete_sequence=["#667eea", "#10b981", "#f59e0b", "#ef4444", "#8b5cf6"],
    )
    st.plotly_chart(fig.update_layout(height=500, xaxis_tickangle=-45))

    _feature_importance(df_model)
