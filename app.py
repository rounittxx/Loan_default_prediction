"""Streamlit entry point — thin shim that wires the views together.

The heavy lifting lives in `core/`, `ml/`, `ui/`, and `views/`. Run with:

    streamlit run app.py
"""
from __future__ import annotations

import warnings
from typing import Callable

import streamlit as st

from core.data_loader import load_application_data
from core.preprocessing import clean_frame, encode_for_model
from ui.sidebar import SidebarState, render_sidebar
from ui.theme import configure_page
from ui.widgets import dataset_summary_chip
from views import (
    advanced_analysis,
    batch_predictions,
    data_exploration,
    ensemble,
    explainability,
    feature_selection,
    hyperparameter_tuning,
    insights,
    model_comparison,
    model_registry,
    model_training,
    overview,
    predictions,
    profit_curve,
    threshold,
)

warnings.filterwarnings("ignore")

_VIEWS: dict[str, Callable] = {
    "Overview": overview.render,
    "Data Exploration": data_exploration.render,
    "Advanced Analysis": advanced_analysis.render,
    "Model Training": model_training.render,
    "Hyperparameter Tuning": hyperparameter_tuning.render,
    "Model Comparison": model_comparison.render,
    "Ensemble Methods": ensemble.render,
    "Predictions": predictions.render,
    "Batch Predictions": batch_predictions.render,
    "Model Explainability": explainability.render,
    "Threshold Optimization": threshold.render,
    "Profit Curve Analysis": profit_curve.render,
    "Feature Selection": feature_selection.render,
    "Model Registry": lambda *_: model_registry.render(),
    "Insights & Recommendations": lambda df_clean, df_model: insights.render(df_clean, df_model),
}

@st.cache_data(show_spinner="Loading dataset...")
def _load(use_demo: bool, sample_size: int | None):
    return load_application_data(use_demo=use_demo, sample_size=sample_size)

@st.cache_data(show_spinner="Cleaning and encoding...")
def _prepare(df):
    cleaned = clean_frame(df)
    encoded = encode_for_model(cleaned)
    return cleaned, encoded

def _dispatch(state: SidebarState, df_clean, df_model, total_rows: int, sampled: bool) -> None:
    page = state.page
    render = _VIEWS.get(page)
    if render is None:
        st.error(f"Unknown page: {page}")
        return

    if page == "Overview":
        render(df_clean, df_clean, sampled, total_rows)
    elif page == "Insights & Recommendations":
        render(df_clean, df_model)
    elif page in {"Data Exploration", "Advanced Analysis"}:
        render(df_clean)
    elif page == "Model Registry":
        render()
    else:
        render(df_model)

def main() -> None:
    configure_page()
    state = render_sidebar()

    sample = None if state.use_full_dataset else state.sample_size
    df, total_rows, sampled = _load(state.use_demo, sample)
    if df is None:
        st.error(
            "Couldn't load `application_train.csv`. Drop it in the project root, "
            "set a `dataset_url` secret, or enable Demo Mode in the sidebar."
        )
        st.stop()

    dataset_summary_chip(len(df), total_rows, sampled)
    df_clean, df_model = _prepare(df)
    _dispatch(state, df_clean, df_model, total_rows, sampled)

if __name__ == "__main__":
    main()
