"""Sidebar: page navigation + dataset settings."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import streamlit as st

PAGE_GROUPS = {
    "Data": ["Overview", "Data Exploration", "Advanced Analysis"],
    "Modeling": [
        "Model Training",
        "Hyperparameter Tuning",
        "Model Comparison",
        "Ensemble Methods",
    ],
    "Predictions": ["Predictions", "Batch Predictions"],
    "Analysis": [
        "Model Explainability",
        "Threshold Optimization",
        "Profit Curve Analysis",
        "Feature Selection",
    ],
    "Management": ["Model Registry", "Insights & Recommendations"],
}

PAGES_NEEDING_FULL_DATA = {
    "Model Training",
    "Hyperparameter Tuning",
    "Model Comparison",
    "Ensemble Methods",
    "Predictions",
    "Batch Predictions",
    "Model Explainability",
    "Threshold Optimization",
    "Profit Curve Analysis",
    "Model Registry",
}

DEFAULT_PAGE = "Overview"

@dataclass
class SidebarState:
    page: str
    use_demo: bool
    use_full_dataset: bool
    sample_size: Optional[int]

def _render_page_picker() -> str:
    selected = st.session_state.get("selected_page", DEFAULT_PAGE)
    for group, pages in PAGE_GROUPS.items():
        st.sidebar.markdown(f"**{group}**")
        for page_name in pages:
            is_active = page_name == selected
            if st.sidebar.button(
                page_name,
                key=f"nav_{page_name}",
                use_container_width=True,
                type="primary" if is_active else "secondary",
            ):
                st.session_state["selected_page"] = page_name
                st.rerun()
        st.sidebar.markdown("")
    return selected

def render_sidebar() -> SidebarState:
    """Draw the sidebar and return the user's choices."""
    st.sidebar.title("Navigation")
    page = _render_page_picker()

    st.sidebar.title("Data Settings")
    use_demo = st.sidebar.checkbox(
        "Use Demo Mode (Sample Data)",
        value=st.session_state.get("use_demo_mode", False),
        help="Use synthetic data when the real CSV isn't available locally",
    )
    st.session_state["use_demo_mode"] = use_demo

    use_full = st.sidebar.checkbox(
        "Use Full Dataset (for Model Training)",
        value=page in PAGES_NEEDING_FULL_DATA,
    )
    sample_size: Optional[int] = None
    if not use_full:
        sample_size = st.sidebar.slider(
            "Sample Size for Exploration",
            min_value=5_000,
            max_value=100_000,
            value=20_000,
            step=5_000,
        )

    return SidebarState(page=page, use_demo=use_demo, use_full_dataset=use_full, sample_size=sample_size)
