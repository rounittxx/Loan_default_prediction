"""Reusable UI bits — kept here so the views stay focused on what to show."""
from __future__ import annotations

from typing import Optional

import pandas as pd
import streamlit as st

def metric_row(metrics: dict[str, str | float | int]) -> None:
    """Render a row of st.metric cards from a dict."""
    cols = st.columns(len(metrics))
    for col, (label, value) in zip(cols, metrics.items()):
        col.metric(label, value)

def warn_models_not_trained(go_to: str = "Model Training") -> None:
    """Standard 'go train a model first' message."""
    st.warning(
        f"Train at least one model first — head over to **{go_to}** "
        "and enable *Use Full Dataset* in the sidebar."
    )

def dataset_summary_chip(rows_loaded: int, total_rows: int, is_sampled: bool) -> None:
    if is_sampled:
        st.sidebar.info(f"Loaded {rows_loaded:,} rows (sample from {total_rows:,} total)")
    else:
        st.sidebar.info(f"Loaded {rows_loaded:,} rows (full dataset)")

def show_dataframe_preview(df: pd.DataFrame, label: str = "Preview", n: int = 10) -> None:
    """Compact head() inside an expander."""
    with st.expander(f"{label} — first {n} rows"):
        st.dataframe(df.head(n), use_container_width=True)

def section(title: str, subtitle: Optional[str] = None) -> None:
    """Visual section break used across pages."""
    st.markdown(f"### {title}")
    if subtitle:
        st.caption(subtitle)
