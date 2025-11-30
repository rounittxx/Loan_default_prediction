"""Model Training page — kicks off ml.training_pipeline and shows the results."""
from __future__ import annotations

import time
from typing import Optional

import pandas as pd
import plotly.express as px
import streamlit as st

from ml.scoring import Scores, confusion_frame
from ml.training_pipeline import PipelineResult, train_baselines

SESSION_KEYS = {
    "Logistic Regression": ("log_model", "y_pred_log", "y_proba_log"),
    "Decision Tree": ("tree_model", "y_pred_tree", "y_proba_tree"),
    "Random Forest": ("rf_model", "y_pred_rf", "y_proba_rf"),
    "XGBoost": ("xgb_model", "y_pred_xgb", "y_proba_xgb"),
    "LightGBM": ("lgb_model", "y_pred_lgb", "y_proba_lgb"),
}

def _persist_pipeline(result: PipelineResult) -> None:
    for k, v in result.splits.items():
        st.session_state[k] = v
    st.session_state["scaler"] = result.scaler

    for model_name, trained in result.models.items():
        model_key, pred_key, proba_key = SESSION_KEYS[model_name]
        st.session_state[model_key] = trained.model
        st.session_state[pred_key] = trained.y_pred
        st.session_state[proba_key] = trained.y_proba

def _render_scores(scores: Scores) -> None:
    cols = st.columns(5)
    cols[0].metric("Accuracy", f"{scores.accuracy:.4f}")
    cols[1].metric("Precision", f"{scores.precision:.4f}")
    cols[2].metric("Recall", f"{scores.recall:.4f}")
    cols[3].metric("F1 Score", f"{scores.f1:.4f}")
    cols[4].metric("ROC-AUC", f"{scores.roc_auc:.4f}" if scores.roc_auc is not None else "N/A")

def _render_confusion(name: str, y_true, y_pred) -> None:
    cm = confusion_frame(y_true, y_pred)
    fig = px.imshow(
        cm,
        labels={"x": "Predicted", "y": "Actual", "color": "Count"},
        x=["Non-Default", "Default"],
        y=["Non-Default", "Default"],
        color_continuous_scale="Blues",
        text_auto=True,
        aspect="auto",
        title=f"{name} — Confusion Matrix",
    )
    st.plotly_chart(fig.update_layout(height=380))

def _options_panel() -> dict:
    left, right = st.columns(2)
    with left:
        use_smote = st.checkbox(
            "Use SMOTE for class imbalance", value=True,
            help="Synthetic Minority Oversampling — only applied if imblearn is installed.",
        )
        use_cw = st.checkbox(
            "Use class weights", value=True,
            help="Inverse-frequency weights for the imbalanced target.",
        )
    with right:
        st.caption("Feature selection lives on its own page now.")
    return {"use_smote": use_smote, "use_class_weights": use_cw}

def render(df_model: pd.DataFrame) -> None:
    st.header("Model Training")
    st.info(f"Training on {len(df_model):,} records. This may take a few minutes on the full dataset.")

    options = _options_panel()
    if not st.button("Train Models", type="primary"):
        st.info("Pick your options above and hit *Train Models* to kick things off.")
        return

    if "TARGET" not in df_model.columns:
        st.error("TARGET column not found — make sure you loaded `application_train.csv`.")
        return

    progress = st.progress(0)
    status = st.empty()
    started = time.time()

    try:
        with st.spinner("Training... grab a coffee."):
            status.text("Running pipeline...")
            progress.progress(20)
            result = train_baselines(df_model, **options)
            progress.progress(80)
            _persist_pipeline(result)
            progress.progress(100)
    except Exception as exc:
        st.error(f"Training failed: {exc}")
        st.exception(exc)
        return

    status.text("Done.")
    st.success(f"Trained {len(result.models)} model(s) in {time.time() - started:.1f}s.")

    y_test = result.splits["y_test"]
    for name, trained in result.models.items():
        st.subheader(name)
        _render_scores(trained.scores)
        _render_confusion(name, y_test, trained.y_pred)

    progress.empty()
    status.empty()
