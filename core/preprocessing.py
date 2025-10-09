"""
Feature engineering and cleaning for the Home Credit dataset.

Two stages:
  1. clean_frame  — domain feature engineering on the raw data
  2. encode_for_model — imputation, label encoding, and outlier capping

Keeping these separate means the EDA pages can show the engineered
features without forcing categorical columns through label encoding.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

EMPLOYMENT_SENTINEL = 365243

EXT_SOURCE_COLS = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
CAP_FEATURES = ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "CREDIT_INCOME_RATIO"]

def cap_iqr(series: pd.Series, k: float = 1.5) -> pd.Series:
    """Standard Tukey-style IQR clip."""
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    return series.clip(lower=q1 - k * iqr, upper=q3 + k * iqr)

def _have(df: pd.DataFrame, cols: Iterable[str]) -> bool:
    return set(cols).issubset(df.columns)

def _engineer_ratios(df: pd.DataFrame) -> None:
    """Add the ratio / interaction features used downstream."""
    if _have(df, ["AMT_CREDIT", "AMT_INCOME_TOTAL"]):
        df["CREDIT_INCOME_RATIO"] = df["AMT_CREDIT"] / df["AMT_INCOME_TOTAL"].replace({0: np.nan})
        df["CREDIT_INCOME_RATIO_SQ"] = df["CREDIT_INCOME_RATIO"] ** 2
        df["CREDIT_INCOME_RATIO_SQRT"] = np.sqrt(df["CREDIT_INCOME_RATIO"].clip(lower=0))

    if _have(df, ["AMT_ANNUITY", "AMT_INCOME_TOTAL"]):
        df["ANNUITY_INCOME_RATIO"] = df["AMT_ANNUITY"] / df["AMT_INCOME_TOTAL"].replace({0: np.nan})
        df["ANNUITY_INCOME_RATIO_SQ"] = df["ANNUITY_INCOME_RATIO"] ** 2

    if _have(df, ["AMT_CREDIT", "AMT_ANNUITY"]):
        df["CREDIT_ANNUITY_RATIO"] = df["AMT_CREDIT"] / df["AMT_ANNUITY"].replace({0: np.nan})
        df["CREDIT_ANNUITY_DIFF"] = df["AMT_CREDIT"] - df["AMT_ANNUITY"]

    if _have(df, ["AGE", "EMPLOY_YEARS"]):
        df["AGE_EMPLOY_INTERACTION"] = df["AGE"] * df["EMPLOY_YEARS"]
        df["AGE_EMPLOY_RATIO"] = df["AGE"] / (df["EMPLOY_YEARS"].replace({0: np.nan}) + 1)

def _engineer_external_sources(df: pd.DataFrame) -> None:
    present = [c for c in EXT_SOURCE_COLS if c in df.columns]
    if not present:
        return
    df["EXT_SOURCES_MEAN"] = df[present].mean(axis=1)
    df["EXT_SOURCES_STD"] = df[present].std(axis=1)
    df["EXT_SOURCES_MAX"] = df[present].max(axis=1)
    df["EXT_SOURCES_MIN"] = df[present].min(axis=1)

def _engineer_bins(df: pd.DataFrame) -> None:
    if "AGE" in df.columns:
        df["AGE_BINNED"] = pd.cut(df["AGE"], bins=[0, 25, 35, 45, 55, 100], labels=[0, 1, 2, 3, 4]).astype(float)
    if "AMT_INCOME_TOTAL" in df.columns:
        q = df["AMT_INCOME_TOTAL"].quantile([0, 0.25, 0.5, 0.75, 1.0])
        df["INCOME_BINNED"] = pd.cut(df["AMT_INCOME_TOTAL"], bins=q, labels=[0, 1, 2, 3], include_lowest=True).astype(float)

def clean_frame(df: pd.DataFrame, missing_threshold: float = 0.40) -> pd.DataFrame:
    """Drop sparse columns, fix the DAYS_EMPLOYED sentinel, add features.

    Returns a copy — never mutates the input.
    """
    out = df.copy()

    sparse = out.isnull().mean()
    out = out.drop(columns=sparse[sparse > missing_threshold].index.tolist())

    if "DAYS_EMPLOYED" in out.columns:
        out["DAYS_EMPLOYED"] = out["DAYS_EMPLOYED"].replace(EMPLOYMENT_SENTINEL, np.nan)

    if "DAYS_BIRTH" in out.columns:
        out["AGE"] = -out["DAYS_BIRTH"] / 365.0
    if "DAYS_EMPLOYED" in out.columns:
        out["EMPLOY_YEARS"] = -out["DAYS_EMPLOYED"] / 365.0

    _engineer_ratios(out)
    _engineer_external_sources(out)
    _engineer_bins(out)

    if _have(out, ["AMT_CREDIT", "AMT_ANNUITY", "AMT_INCOME_TOTAL"]):
        out["TOTAL_AMOUNT"] = out["AMT_CREDIT"] + out["AMT_ANNUITY"] + out["AMT_INCOME_TOTAL"]
        out["WEIGHTED_CREDIT_SCORE"] = (
            out["AMT_CREDIT"] * 0.4 + out["AMT_INCOME_TOTAL"] * 0.3 + out["AMT_ANNUITY"] * 0.3
        )

    for col in ("AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY"):
        if col in out.columns:
            out[f"{col}_LOG"] = np.log1p(out[col].clip(lower=0))

    return out

def encode_for_model(df: pd.DataFrame) -> pd.DataFrame:
    """Final pre-modelling pass: impute, label-encode, IQR-cap.

    The output is fully numeric and safe to hand to sklearn.
    """
    out = df.copy()

    numeric = out.select_dtypes(include=["int64", "float64"]).columns.tolist()
    numeric = [c for c in numeric if c not in ("SK_ID_CURR", "TARGET")]
    if numeric:
        out[numeric] = SimpleImputer(strategy="median").fit_transform(out[numeric])

    for col in out.select_dtypes(include=["object"]).columns:
        out[col] = out[col].fillna("MISSING")
        out[col] = pd.Categorical(out[col]).codes

    for col in (c for c in CAP_FEATURES if c in out.columns):
        out[col] = cap_iqr(out[col])

    return out
