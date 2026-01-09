"""Feature selection — rank features and pick a subset for retraining."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from ui.widgets import warn_models_not_trained

try:
    from utils.feature_selection import (
        get_feature_importance_scores,
        select_features_by_importance,
        select_k_best_features,
    )
    _AVAILABLE = True
except Exception:
    _AVAILABLE = False

def _importance_tab() -> None:
    st.subheader("Importance scores")
    if not _AVAILABLE:
        st.error("`utils.feature_selection` couldn't be imported — check your environment.")
        return
    if not st.button("Calculate importance", type="primary"):
        return

    X_train = st.session_state["X_train"]
    y_train = st.session_state["y_train"]
    with st.spinner("Scoring features..."):
        scores = get_feature_importance_scores(X_train, y_train)
    st.session_state["feature_importance_scores"] = scores

    top = scores.head(20).reset_index().rename(columns={"index": "Feature"})
    fig = px.bar(
        top, x="combined_score", y="Feature", orientation="h",
        title="Top 20 features by combined importance",
        color="combined_score", color_continuous_scale="Viridis",
    ).update_layout(height=600, yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig)
    st.dataframe(scores.head(30))

def _selection_tab() -> None:
    st.subheader("Pick the top-N")
    if "feature_importance_scores" not in st.session_state:
        st.warning("Calculate importance first on the previous tab.")
        return

    scores = st.session_state["feature_importance_scores"]
    n_max = min(50, len(st.session_state["X_train"].columns))
    n = st.slider("Features to keep", 10, n_max, min(20, n_max))
    if st.button("Select", type="primary"):
        chosen = scores.head(n).index.tolist()
        st.session_state["selected_features"] = chosen
        st.success(f"Kept {len(chosen)} features.")
        st.dataframe(pd.DataFrame({"Feature": chosen}))

def _comparison_tab() -> None:
    st.subheader("Compare selection methods")
    if not _AVAILABLE:
        st.error("`utils.feature_selection` couldn't be imported.")
        return
    if not st.button("Compare", type="primary"):
        return

    X_train = st.session_state["X_train"]
    y_train = st.session_state["y_train"]
    with st.spinner("Running selectors..."):
        _, kbest = select_k_best_features(X_train, y_train, k=20)
        try:
            _, rf_top = select_features_by_importance(X_train, y_train, n_features=20)
        except Exception as exc:
            st.warning(f"RF importance failed: {exc}")
            rf_top = []

    st.dataframe(pd.DataFrame({
        "Method": ["K-Best (F-test)", "Random Forest importance"],
        "# Features": [len(kbest), len(rf_top)],
        "Top 5": [", ".join(kbest[:5]), ", ".join(rf_top[:5])],
    }))

def render(df_model: pd.DataFrame) -> None:
    st.header("Feature Selection")
    st.info("Rank features and keep the most informative ones.")
    if "X_train" not in st.session_state:
        warn_models_not_trained()
        return

    tabs = st.tabs(["Importance scores", "Pick top-N", "Compare methods"])
    with tabs[0]:
        _importance_tab()
    with tabs[1]:
        _selection_tab()
    with tabs[2]:
        _comparison_tab()
