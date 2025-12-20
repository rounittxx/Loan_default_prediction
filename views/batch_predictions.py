"""Batch predictions — score an uploaded CSV against the trained model."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from core.batch_inference import prepare_batch
from ml.scoring import risk_band
from ui.widgets import warn_models_not_trained

def _summary_row(results: pd.DataFrame) -> None:
    counts = results["Risk_Level"].value_counts()
    cols = st.columns(4)
    cols[0].metric("Total Records", len(results))
    cols[1].metric("High Risk", int(counts.get("High", 0)))
    cols[2].metric("Medium Risk", int(counts.get("Medium", 0)))
    cols[3].metric("Low Risk", int(counts.get("Low", 0)))

def _score(batch_df: pd.DataFrame) -> pd.DataFrame:
    model = st.session_state["log_model"]
    scaler = st.session_state["scaler"]
    feature_cols = list(st.session_state["X_train"].columns)

    X, ids = prepare_batch(batch_df, feature_cols)
    scaled = scaler.transform(X)

    probs = model.predict_proba(scaled)[:, 1]
    out = batch_df.copy() if "SK_ID_CURR" in batch_df.columns else pd.DataFrame(index=range(len(probs)))
    if "SK_ID_CURR" not in out.columns:
        out["SK_ID_CURR"] = ids.values
    out["Default_Probability"] = probs
    out["Predicted_Default"] = (probs >= 0.5).astype(int)
    out["Risk_Level"] = [risk_band(p) for p in probs]
    return out

def render(df_model: pd.DataFrame) -> None:
    st.header("Batch Predictions")
    if "log_model" not in st.session_state:
        warn_models_not_trained()
        return

    st.info("Upload a CSV with the same shape as `application_train.csv`.")
    uploaded = st.file_uploader("Choose a CSV file", type="csv")
    if uploaded is None:
        return

    try:
        batch_df = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Couldn't read that CSV: {exc}")
        return

    st.success(f"Loaded {len(batch_df):,} records.")
    with st.expander("Preview — first 10 rows"):
        st.dataframe(batch_df.head(10), use_container_width=True)

    if not st.button("Generate Predictions", type="primary"):
        return

    try:
        with st.spinner("Scoring..."):
            results = _score(batch_df)
    except Exception as exc:
        st.error(f"Scoring failed: {exc}")
        st.exception(exc)
        return

    st.success(f"Predictions generated for {len(results):,} records.")
    _summary_row(results)

    st.subheader("Results")
    st.dataframe(results)

    st.download_button(
        "Download Predictions as CSV",
        data=results.to_csv(index=False),
        file_name="predictions.csv",
        mime="text/csv",
    )
