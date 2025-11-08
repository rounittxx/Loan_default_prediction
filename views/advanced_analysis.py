"""Advanced analysis: risk drivers, organization breakdowns, timing, missingness."""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

ANALYSIS_SAMPLE_DEFAULT = 30_000

def _resample(df: pd.DataFrame) -> pd.DataFrame:
    if len(df) <= ANALYSIS_SAMPLE_DEFAULT:
        return df
    n = st.sidebar.slider(
        "Sample Size for Advanced Analysis",
        10_000,
        min(len(df), 50_000),
        ANALYSIS_SAMPLE_DEFAULT,
        step=5_000,
        key="advanced_analysis_sample",
    )
    sampled = df.sample(n=min(n, len(df)), random_state=42)
    st.info(f"Using {len(sampled):,} rows for analysis (from {len(df):,}).")
    return sampled

def _bar(series: pd.Series, title: str, color: str, horizontal: bool = False, xlabel: str = "Default Rate") -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    series.plot(kind="barh" if horizontal else "bar", ax=ax, color=color)
    ax.set(title=title, xlabel=xlabel)
    if not horizontal:
        ax.tick_params(axis="x", rotation=45)
    st.pyplot(fig)

def _risk_factors_tab(df: pd.DataFrame) -> None:
    st.subheader("Key Risk Factors")
    if "TARGET" not in df.columns:
        st.info("Risk factor analysis needs the TARGET column. Use the training CSV.")
        return

    if "NAME_INCOME_TYPE" in df.columns:
        left, right = st.columns(2)
        with left:
            inc = df.groupby("NAME_INCOME_TYPE")["TARGET"].agg(["mean", "count"])
            inc = inc[inc["count"] >= 100].sort_values("mean", ascending=False)
            _bar(inc["mean"], "Default Rate by Income Type", "#e74c3c", horizontal=True)
        with right:
            if "NAME_HOUSING_TYPE" in df.columns:
                hr = df.groupby("NAME_HOUSING_TYPE")["TARGET"].mean().sort_values(ascending=False)
                _bar(hr, "Default Rate by Housing Type", "#c0392b", horizontal=True)

    left, right = st.columns(2)
    with left:
        if "CNT_CHILDREN" in df.columns:
            _bar(df.groupby("CNT_CHILDREN")["TARGET"].mean(), "Default Rate by Children", "#8e44ad")
    with right:
        if "CNT_FAM_MEMBERS" in df.columns:
            fr = df.groupby("CNT_FAM_MEMBERS")["TARGET"].mean()
            fr = fr[fr.index <= 6]
            _bar(fr, "Default Rate by Family Size", "#16a085")

    if "AGE" in df.columns:
        df = df.assign(
            AGE_GROUP=pd.cut(df["AGE"], bins=[0, 30, 40, 50, 60, 100],
                             labels=["<30", "30-40", "40-50", "50-60", "60+"])
        )
        _bar(df.groupby("AGE_GROUP")["TARGET"].mean(), "Default Rate by Age Group", "#3498db")

def _organizations_tab(df: pd.DataFrame) -> None:
    st.subheader("Organization & Occupation")
    if "ORGANIZATION_TYPE" not in df.columns:
        st.info("ORGANIZATION_TYPE column not in this dataset.")
        return

    org = df.groupby("ORGANIZATION_TYPE")["TARGET"].agg(["mean", "count"])
    org = org[org["count"] >= 500].sort_values("mean", ascending=False)

    left, right = st.columns(2)
    with left:
        _bar(org["mean"].head(15), "Top 15 by Default Rate", "#e67e22", horizontal=True)
    with right:
        _bar(org["count"].head(15), "Top 15 by Volume", "#27ae60", horizontal=True, xlabel="Applications")

    if "OCCUPATION_TYPE" in df.columns:
        occ = df.groupby("OCCUPATION_TYPE")["TARGET"].mean().sort_values(ascending=False)
        _bar(occ, "Default Rate by Occupation", "#9b59b6", horizontal=True)

def _timing_tab(df: pd.DataFrame) -> None:
    st.subheader("Application Timing")
    left, right = st.columns(2)

    with left:
        if "WEEKDAY_APPR_PROCESS_START" in df.columns:
            _bar(
                df.groupby("WEEKDAY_APPR_PROCESS_START")["TARGET"].mean(),
                "Default Rate by Application Day",
                "#34495e",
            )

    with right:
        if "HOUR_APPR_PROCESS_START" in df.columns:
            hr = df.groupby("HOUR_APPR_PROCESS_START")["TARGET"].mean()
            fig, ax = plt.subplots(figsize=(10, 5))
            hr.plot(kind="line", marker="o", ax=ax, color="#e74c3c")
            ax.set(title="Default Rate by Application Hour", xlabel="Hour", ylabel="Default Rate")
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)

    if "REGION_RATING_CLIENT" in df.columns:
        _bar(df.groupby("REGION_RATING_CLIENT")["TARGET"].mean(), "Default Rate by Region Rating", "#1abc9c")

def _missingness_tab(df_full: pd.DataFrame) -> None:
    st.subheader("Missing Data Patterns")
    missing = df_full.isnull()
    cols_with_missing = missing.columns[missing.sum() > 0]
    if not len(cols_with_missing):
        st.success("No missing values present.")
        return

    sample = missing[cols_with_missing].sample(n=min(1000, len(missing)), random_state=42)
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(sample.T, cbar=True, yticklabels=True, xticklabels=False, cmap="viridis", ax=ax)
    ax.set_title("Missingness pattern (sampled rows)")
    st.pyplot(fig)

    if "TARGET" in df_full.columns:
        rates = {
            col: df_full.groupby("TARGET")[col].apply(lambda x: x.isnull().mean())
            for col in cols_with_missing[:10]
        }
        if rates:
            fig, ax = plt.subplots(figsize=(10, 6))
            pd.DataFrame(rates).T.plot(kind="barh", ax=ax, color=["#2ecc71", "#e74c3c"])
            ax.set(title="Missing Rate by Target", xlabel="Missing rate")
            ax.legend(["Non-Default", "Default"])
            st.pyplot(fig)

def render(df_clean: pd.DataFrame) -> None:
    st.header("Advanced Analysis & Insights")
    if "TARGET" not in df_clean.columns:
        st.warning("TARGET column not found — some analyses will be skipped.")

    df = _resample(df_clean)
    tabs = st.tabs(["🎯 Risk Factors", "🏢 Organization Analysis", "📅 Application Timing", "📋 Missing Data Patterns"])
    with tabs[0]:
        _risk_factors_tab(df)
    with tabs[1]:
        _organizations_tab(df)
    with tabs[2]:
        _timing_tab(df)
    with tabs[3]:
        _missingness_tab(df_clean)
