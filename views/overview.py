"""Overview page — first thing the user sees after data loads."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from ui.widgets import section

def _target_charts(df: pd.DataFrame) -> None:
    counts = df["TARGET"].value_counts()
    left, right = st.columns(2)

    with left:
        fig = px.pie(
            values=counts.values,
            names=["Non-Default (0)", "Default (1)"],
            title="Target Variable Distribution",
            color_discrete_sequence=["#10b981", "#ef4444"],
            hole=0.4,
        )
        fig.update_traces(textposition="inside", textinfo="percent+label")
        fig.update_layout(showlegend=True, height=400)
        st.plotly_chart(fig)

    with right:
        target_df = pd.DataFrame(
            {"Status": ["Non-Default", "Default"], "Count": [counts.get(0, 0), counts.get(1, 0)]}
        )
        fig = px.bar(
            target_df,
            x="Status",
            y="Count",
            title="Target Count Distribution",
            color="Status",
            color_discrete_map={"Non-Default": "#10b981", "Default": "#ef4444"},
            text="Count",
        )
        fig.update_traces(texttemplate="%{text:,}", textposition="outside")
        fig.update_layout(showlegend=False, height=400, yaxis_title="Number of Applications")
        st.plotly_chart(fig)

def _missing_summary(df_clean: pd.DataFrame) -> None:
    section("Missing Data Summary")
    missing = df_clean.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if missing.empty:
        st.success("No missing values after preprocessing.")
        return
    st.write(f"**Columns with missing values:** {len(missing)}")
    st.dataframe(missing.head(20))

def render(df: pd.DataFrame, df_clean: pd.DataFrame, is_sampled: bool, total_rows: int) -> None:
    st.header("Dataset Overview")

    if is_sampled:
        st.info(f"Showing statistics for a sample of {len(df):,} rows from {total_rows:,} total.")

    has_target = "TARGET" in df.columns
    default_rate = df["TARGET"].mean() * 100 if has_target else None

    cols = st.columns(4)
    cols[0].metric(
        "Loaded Records" if is_sampled else "Total Records",
        f"{len(df):,}",
        f"of {total_rows:,}" if is_sampled else None,
    )
    cols[1].metric("Total Features", len(df.columns))
    cols[2].metric("Default Rate", f"{default_rate:.2f}%" if has_target else "N/A")
    cols[3].metric("Non-Default Rate", f"{100 - default_rate:.2f}%" if has_target else "N/A")

    if has_target:
        section("Target Distribution")
        _target_charts(df)
    else:
        st.warning(
            "TARGET column not found — looks like the test split. "
            "Use `application_train.csv` if you want to see model targets."
        )

    section("Dataset Information")
    if is_sampled:
        st.write(f"**Loaded shape:** {df.shape[0]:,} × {df.shape[1]} (sample)")
        st.write(f"**Total dataset size:** {total_rows:,} × {df.shape[1]}")
    else:
        st.write(f"**Original shape:** {df.shape[0]:,} × {df.shape[1]}")
    st.write(f"**After preprocessing:** {df_clean.shape[0]:,} × {df_clean.shape[1]}")

    _missing_summary(df_clean)

    section("Key Statistics")
    cols_of_interest = [c for c in ("AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "CNT_CHILDREN") if c in df_clean.columns]
    if cols_of_interest:
        st.dataframe(df_clean[cols_of_interest].describe())
