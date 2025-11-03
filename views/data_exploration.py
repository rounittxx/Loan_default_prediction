"""Data exploration page — four tabs of charts on the cleaned frame."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns
import streamlit as st

VIZ_SAMPLE_DEFAULT = 20_000
TARGET_COLORS = {0: "#10b981", 1: "#ef4444"}

def _resample_for_viz(df: pd.DataFrame) -> pd.DataFrame:
    """Plotting hundreds of thousands of points hurts. Sample down."""
    if len(df) <= VIZ_SAMPLE_DEFAULT:
        return df
    n = st.sidebar.slider(
        "Sample Size for Visualizations",
        5_000,
        min(len(df), 50_000),
        VIZ_SAMPLE_DEFAULT,
        step=5_000,
        help="Smaller = faster",
    )
    sampled = df.sample(n=min(n, len(df)), random_state=42)
    st.info(f"Using {len(sampled):,} rows for visualizations (from {len(df):,}).")
    return sampled

def _financial_tab(df: pd.DataFrame) -> None:
    st.subheader("Financial Features")

    left, right = st.columns(2)
    with left:
        st.plotly_chart(
            px.histogram(df, x="AMT_INCOME_TOTAL", nbins=50, title="Income Distribution",
                         color_discrete_sequence=["#667eea"]).update_layout(height=400)
        )
    with right:
        st.plotly_chart(
            px.histogram(df, x="AMT_CREDIT", nbins=50, title="Credit Amount Distribution",
                         color_discrete_sequence=["#10b981"]).update_layout(height=400)
        )

    if "TARGET" not in df.columns:
        st.warning("TARGET column not found — skipping default-vs-feature charts.")
        return

    left, right = st.columns(2)
    with left:
        st.plotly_chart(
            px.box(df, x="TARGET", y="AMT_INCOME_TOTAL", color="TARGET",
                   title="Income vs Default", color_discrete_map=TARGET_COLORS).update_layout(height=400, showlegend=False)
        )
    with right:
        scatter = df.sample(n=min(5_000, len(df)), random_state=42)
        st.plotly_chart(
            px.scatter(scatter, x="AMT_INCOME_TOTAL", y="AMT_CREDIT", color="TARGET",
                       title="Income vs Credit by Default", opacity=0.6,
                       color_discrete_map=TARGET_COLORS).update_layout(height=400)
        )

    if "CREDIT_INCOME_RATIO" in df.columns:
        st.plotly_chart(
            px.box(df, x="TARGET", y="CREDIT_INCOME_RATIO", color="TARGET",
                   title="Credit/Income Ratio vs Default",
                   color_discrete_map=TARGET_COLORS).update_layout(height=400, showlegend=False)
        )

def _default_rate_bar(df: pd.DataFrame, group_col: str, title: str, horizontal: bool = True) -> None:
    rates = pd.crosstab(df[group_col], df["TARGET"], normalize="index") * 100
    rate_df = pd.DataFrame({group_col: rates.index, "Default Rate": rates.get(1, 0).values}).sort_values("Default Rate")
    fig = px.bar(
        rate_df,
        x="Default Rate" if horizontal else group_col,
        y=group_col if horizontal else "Default Rate",
        orientation="h" if horizontal else "v",
        title=title,
        color="Default Rate",
        color_continuous_scale="Reds",
    )
    st.plotly_chart(fig.update_layout(height=400, showlegend=False))

def _demographics_tab(df: pd.DataFrame) -> None:
    st.subheader("Demographics")

    if "CODE_GENDER" in df.columns:
        left, right = st.columns(2)
        with left:
            _default_rate_bar(df, "CODE_GENDER", "Default Rate by Gender", horizontal=False)
        with right:
            if "NAME_EDUCATION_TYPE" in df.columns:
                _default_rate_bar(df, "NAME_EDUCATION_TYPE", "Default Rate by Education")

    if "AGE" in df.columns:
        left, right = st.columns(2)
        with left:
            st.plotly_chart(
                px.histogram(df, x="AGE", color="TARGET", nbins=30,
                             title="Age Distribution by Default", barmode="overlay", opacity=0.7,
                             color_discrete_map=TARGET_COLORS).update_layout(height=400)
            )
        with right:
            st.plotly_chart(
                px.box(df, x="TARGET", y="AGE", color="TARGET",
                       title="Age vs Default",
                       color_discrete_map=TARGET_COLORS).update_layout(height=400, showlegend=False)
            )

    if "NAME_FAMILY_STATUS" in df.columns:
        _default_rate_bar(df, "NAME_FAMILY_STATUS", "Default Rate by Family Status")

def _correlations_tab(df: pd.DataFrame) -> None:
    st.subheader("Correlations")

    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    if "TARGET" in numeric:
        corr = df[numeric].corr()["TARGET"].drop("TARGET").sort_values(ascending=False)
        top = corr.head(15)
        fig, ax = plt.subplots(figsize=(8, 8))
        top.plot(kind="barh", ax=ax, color="steelblue")
        ax.set(title="Top Features Correlated with Default", xlabel="Correlation")
        st.pyplot(fig)

    key = [c for c in ("AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "CNT_CHILDREN",
                       "EXT_SOURCE_2", "EXT_SOURCE_3", "AGE", "EMPLOY_YEARS") if c in df.columns]
    if key:
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(df[key].corr(), annot=True, cmap="coolwarm", center=0, fmt=".2f", square=True, ax=ax)
        ax.set_title("Correlation Heatmap — Key Features")
        st.pyplot(fig)

def _distributions_tab(df: pd.DataFrame) -> None:
    st.subheader("Distributions")
    ext_cols = [c for c in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3") if c in df.columns]
    if ext_cols:
        fig, ax = plt.subplots(figsize=(10, 5))
        for col in ext_cols:
            sns.kdeplot(data=df, x=col, fill=True, label=col, ax=ax)
        ax.set(title="External Credit Score Distributions", xlabel="Score (0–1)")
        ax.legend()
        st.pyplot(fig)

    if "EMPLOY_YEARS" in df.columns:
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.histplot(data=df, x="EMPLOY_YEARS", kde=True, color="teal", ax=ax, bins=30)
        ax.set(title="Employment Length", xlabel="Years")
        st.pyplot(fig)

def render(df_clean: pd.DataFrame) -> None:
    st.header("Data Exploration")
    df = _resample_for_viz(df_clean)
    tabs = st.tabs(["Financial Features", "Demographics", "Correlations", "Distributions"])
    with tabs[0]:
        _financial_tab(df)
    with tabs[1]:
        _demographics_tab(df)
    with tabs[2]:
        _correlations_tab(df)
    with tabs[3]:
        _distributions_tab(df)
