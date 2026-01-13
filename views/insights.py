"""Insights & recommendations — quick narrative summary off the cleaned data."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from ml.scoring import score_predictions

def _quick_insights(df_clean: pd.DataFrame) -> list[str]:
    """Pull a few headline numbers worth surfacing on the landing summary."""
    out: list[str] = []
    rate = df_clean["TARGET"].mean() * 100
    out.append(f"**Default Rate**: {rate:.2f}% of applicants default on their loans.")

    if "EXT_SOURCE_2" in df_clean.columns:
        means = df_clean.groupby("TARGET")["EXT_SOURCE_2"].mean()
        if len(means) == 2:
            out.append(
                f"**External Source 2**: defaulters average {means[1]:.3f} "
                f"vs {means[0]:.3f} for non-defaulters."
            )
    if "AMT_INCOME_TOTAL" in df_clean.columns:
        means = df_clean.groupby("TARGET")["AMT_INCOME_TOTAL"].mean()
        if len(means) == 2:
            out.append(
                f"**Income gap**: defaulters earn ${means[1]:,.0f} avg "
                f"vs ${means[0]:,.0f} for non-defaulters."
            )
    if "AGE" in df_clean.columns:
        means = df_clean.groupby("TARGET")["AGE"].mean()
        if len(means) == 2:
            out.append(
                f"**Age**: average defaulter is {means[1]:.1f} years old "
                f"vs {means[0]:.1f} for non-defaulters."
            )
    return out

_RECOMMENDATIONS = [
    "**Lean on external credit scores** — `EXT_SOURCE_2/3` carry the strongest signal.",
    "**Verify income** more strictly for applicants below the median.",
    "**Tier customers by risk band** so policy can differ for high-risk applicants.",
    "**Tune the threshold** to fit your real cost of false positives vs false negatives.",
    "**Monitor and retrain** — distributions drift over time.",
    "**Engineer interaction features** (income × employment, credit × age) for more lift.",
    "**Try ensembles** (Random Forest, XGBoost, LightGBM) — they usually beat the linear baseline.",
]

def _current_model_summary() -> None:
    if "log_model" not in st.session_state:
        return
    st.subheader("Current model — quick scorecard")
    scores = score_predictions(
        st.session_state["y_test"],
        st.session_state["y_pred_log"],
        st.session_state["y_proba_log"],
    )
    cols = st.columns(4)
    cols[0].metric("ROC-AUC", f"{scores.roc_auc:.4f}" if scores.roc_auc is not None else "—")
    cols[1].metric("Accuracy", f"{scores.accuracy:.4f}")
    cols[2].metric("Precision", f"{scores.precision:.4f}")
    cols[3].metric("Recall", f"{scores.recall:.4f}")

def render(df_clean: pd.DataFrame, df_model: pd.DataFrame) -> None:
    st.header("Insights & Recommendations")

    if "TARGET" not in df_clean.columns:
        st.warning("`TARGET` column not present — load `application_train.csv` for the full insights view.")
        return

    st.subheader("Key insights")
    for line in _quick_insights(df_clean):
        st.markdown(f"- {line}")

    st.subheader("Business recommendations")
    for rec in _RECOMMENDATIONS:
        st.markdown(f"- {rec}")

    _current_model_summary()
