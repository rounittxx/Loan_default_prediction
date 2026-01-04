"""Profit curve — pick the threshold that maximizes expected $ given business costs."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix

from ui.widgets import warn_models_not_trained

def _business_inputs() -> tuple[float, float, float]:
    cols = st.columns(3)
    with cols[0]:
        revenue = st.number_input("Revenue per approved loan ($)", min_value=0.0, value=1000.0, step=100.0)
    with cols[1]:
        fp_cost = st.number_input("Cost per false positive ($)", min_value=0.0, value=500.0, step=50.0)
    with cols[2]:
        fn_cost = st.number_input("Cost per false negative ($)", min_value=0.0, value=2000.0, step=100.0)
    return revenue, fp_cost, fn_cost

def _profit_at(y_test, y_proba, t: float, revenue: float, fp_cost: float, fn_cost: float):
    """Return (profit, tn, fp, fn, tp) at a given threshold."""
    y_pred = (y_proba >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    revenue_total = (tp + tn + fp) * revenue
    cost_total = fp * fp_cost + fn * fn_cost
    return revenue_total - cost_total, tn, fp, fn, tp

def _profit_chart(thresholds, profits, optimal_t: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=thresholds, y=profits, mode="lines", name="Profit",
        line=dict(color="#10b981", width=3),
        fill="tozeroy", fillcolor="rgba(16,185,129,0.2)",
    ))
    fig.add_trace(go.Scatter(
        x=[optimal_t, optimal_t], y=[profits.min(), profits.max()],
        mode="lines", name=f"Optimal ({optimal_t:.2f})",
        line=dict(color="#ef4444", width=2, dash="dash"),
    ))
    return fig.update_layout(
        title="Profit curve — revenue vs risk", xaxis_title="Threshold",
        yaxis_title="Expected profit ($)", height=500, hovermode="x unified",
    )

def _comparison_table(y_test, y_proba, optimal_t: float, optimal_profit: float,
                      revenue: float, fp_cost: float, fn_cost: float) -> pd.DataFrame:
    default_profit, tn_d, fp_d, fn_d, tp_d = _profit_at(y_test, y_proba, 0.5, revenue, fp_cost, fn_cost)
    _, tn, fp, fn, tp = _profit_at(y_test, y_proba, optimal_t, revenue, fp_cost, fn_cost)
    return pd.DataFrame({
        "Metric": ["Threshold", "Expected profit", "Approvals", "False positives", "False negatives"],
        "Default (0.5)": [0.5, f"${default_profit:,.0f}", tp_d + tn_d + fp_d, fp_d, fn_d],
        "Optimal": [optimal_t, f"${optimal_profit:,.0f}", tp + tn + fp, fp, fn],
        "Δ": [
            f"{optimal_t - 0.5:+.3f}",
            f"${optimal_profit - default_profit:+,.0f}",
            f"{(tp + tn + fp) - (tp_d + tn_d + fp_d):+,}",
            f"{fp - fp_d:+,}",
            f"{fn - fn_d:+,}",
        ],
    })

def render(df_model: pd.DataFrame) -> None:
    st.header("Profit Curve Analysis")
    if "log_model" not in st.session_state:
        warn_models_not_trained()
        return

    st.info("Pick the threshold that maximizes expected profit given the business cost structure.")

    revenue, fp_cost, fn_cost = _business_inputs()
    y_test = st.session_state["y_test"]
    y_proba = st.session_state["y_proba_log"]

    thresholds = np.arange(0.1, 0.9, 0.01)
    profits = np.array([
        _profit_at(y_test, y_proba, t, revenue, fp_cost, fn_cost)[0] for t in thresholds
    ])

    optimal_idx = int(np.argmax(profits))
    optimal_t = float(thresholds[optimal_idx])
    optimal_profit = float(profits[optimal_idx])

    st.plotly_chart(_profit_chart(thresholds, profits, optimal_t))

    st.subheader("At the optimal threshold")
    _, tn, fp, fn, tp = _profit_at(y_test, y_proba, optimal_t, revenue, fp_cost, fn_cost)
    cols = st.columns(4)
    cols[0].metric("Optimal threshold", f"{optimal_t:.3f}")
    cols[1].metric("Expected profit", f"${optimal_profit:,.0f}")
    cols[2].metric("Total approvals", f"{tp + tn + fp:,}")
    cols[3].metric("True positives", f"{tp:,}")

    st.subheader("Cost breakdown")
    breakdown = pd.DataFrame({
        "Category": ["Revenue (TP)", "Revenue (other approvals)",
                     "Cost (FP)", "Cost (FN)", "Net profit"],
        "Amount": [
            tp * revenue, (tn + fp) * revenue,
            -fp * fp_cost, -fn * fn_cost, optimal_profit,
        ],
    })
    breakdown["Amount"] = breakdown["Amount"].apply(lambda x: f"${x:,.0f}")
    st.dataframe(breakdown)

    st.subheader("Default vs optimal")
    st.dataframe(_comparison_table(y_test, y_proba, optimal_t, optimal_profit,
                                   revenue, fp_cost, fn_cost))
