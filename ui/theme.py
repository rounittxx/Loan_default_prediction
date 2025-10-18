"""Page configuration + a small block of CSS."""
from __future__ import annotations

import streamlit as st

_PAGE_CONFIG = {
    "page_title": "Loan Default Prediction",
    "layout": "wide",
    "initial_sidebar_state": "expanded",
}

_CSS = """
<style>
h1 { text-align: center; color: #1f2937; margin-bottom: 1rem; }
h2 {
    color: #374151;
    border-bottom: 2px solid #e5e7eb;
    padding-bottom: 0.5rem;
    margin-top: 1.5rem;
}
.stButton > button {
    border-radius: 6px;
    transition: all 0.2s ease;
    font-weight: 500;
}
.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
}
[data-testid="stSidebar"] { background-color: #fafafa; }
.stMetric {
    background-color: #ffffff;
    padding: 1rem;
    border-radius: 8px;
    border: 1px solid #e5e7eb;
}
</style>
"""

def configure_page() -> None:
    """Run once at app start. Safe to call repeatedly — set_page_config will
    raise on a second call, which we swallow.
    """
    try:
        st.set_page_config(**_PAGE_CONFIG)
    except Exception:
        pass
    st.markdown(_CSS, unsafe_allow_html=True)
