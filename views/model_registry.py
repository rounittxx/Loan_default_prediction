"""Model registry — list saved models and persist the current logistic regression."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from core.model_io import MODEL_DIR, ModelBundle, list_saved_models, save_model_bundle
from ml.scoring import score_predictions

def _registry_table() -> pd.DataFrame:
    """One row per saved bundle, joining metadata where available."""
    rows = []
    for pkl in list_saved_models():
        meta_path = pkl.parent / f"{pkl.stem}_metadata.json"
        meta = {}
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text())
            except json.JSONDecodeError:
                pass
        rows.append({
            "Model": pkl.stem,
            "Version": meta.get("version", "—"),
            "Created": meta.get("created", "—"),
            "Type": meta.get("model_type", "—"),
            "ROC-AUC": meta.get("roc_auc", "—"),
            "Accuracy": meta.get("accuracy", "—"),
        })
    return pd.DataFrame(rows)

def _save_panel() -> None:
    st.subheader("Save current model")
    if "log_model" not in st.session_state:
        st.warning("Train a model first — nothing to save.")
        return

    name = st.text_input("Model name", value="logistic_regression")
    version = st.text_input("Version", value="1.0.0")
    if not st.button("Save to registry", type="primary"):
        return

    scores = score_predictions(
        st.session_state["y_test"],
        st.session_state["y_pred_log"],
        st.session_state["y_proba_log"],
    )
    bundle = ModelBundle(
        model=st.session_state["log_model"],
        scaler=st.session_state.get("scaler"),
        feature_names=list(st.session_state["X_train"].columns),
        metrics=scores.as_dict(),
        name=name,
        version=version,
    )
    try:
        path = save_model_bundle(bundle)
        st.success(f"Saved → `{path}`")
        st.rerun()
    except Exception as exc:
        st.error(f"Couldn't save: {exc}")

def render() -> None:
    st.header("Model Registry")
    st.info(f"Models live under `{MODEL_DIR}/`. Each save writes a pickle plus a metadata JSON.")

    table = _registry_table()
    if table.empty:
        st.info("No models saved yet.")
    else:
        st.subheader("Registered models")
        st.dataframe(table)

    _save_panel()
