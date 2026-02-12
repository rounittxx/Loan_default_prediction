"""Tests for core.preprocessing and core.batch_inference."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.batch_inference import align_to_training_features, prepare_batch
from core.preprocessing import cap_iqr, clean_frame, encode_for_model


def _sample_frame() -> pd.DataFrame:
    return pd.DataFrame({
        "SK_ID_CURR": [1, 2, 3],
        "AMT_INCOME_TOTAL": [200_000, 300_000, 150_000],
        "AMT_CREDIT": [400_000, 600_000, 300_000],
        "AMT_ANNUITY": [25_000, 35_000, 20_000],
        "DAYS_BIRTH": [-10_000, -12_000, -9_000],
        "DAYS_EMPLOYED": [-2_000, -3_000, -1_500],
        "EXT_SOURCE_2": [0.7, 0.8, 0.6],
        "EXT_SOURCE_3": [0.6, 0.7, 0.5],
        "TARGET": [0, 1, 0],
    })


def test_clean_frame_engineers_features():
    cleaned = clean_frame(_sample_frame())
    assert {"AGE", "EMPLOY_YEARS", "CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO"} <= set(cleaned.columns)
    assert (cleaned["AGE"] > 0).all()
    assert pytest.approx(cleaned.loc[0, "CREDIT_INCOME_RATIO"], rel=1e-3) == 2.0


def test_clean_frame_handles_employment_sentinel():
    df = _sample_frame()
    df.loc[0, "DAYS_EMPLOYED"] = 365_243
    cleaned = clean_frame(df)
    assert pd.isna(cleaned.loc[0, "EMPLOY_YEARS"]) or cleaned.loc[0, "EMPLOY_YEARS"] == 0


def test_encode_for_model_no_nans():
    encoded = encode_for_model(clean_frame(_sample_frame()))
    assert encoded.isnull().sum().sum() == 0
    assert encoded.select_dtypes(include="object").shape[1] == 0


def test_cap_iqr_reduces_outliers():
    s = pd.Series([1, 2, 3, 4, 5, 1000])
    capped = cap_iqr(s)
    assert capped.max() < 1000


def test_align_to_training_features_pads_missing():
    df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    aligned = align_to_training_features(df, ["a", "b", "c"])
    assert list(aligned.columns) == ["a", "b", "c"]
    assert (aligned["c"] == 0).all()


def test_prepare_batch_returns_aligned_frame_and_ids():
    df = _sample_frame()
    feature_cols = list(encode_for_model(clean_frame(df)).columns)
    X, ids = prepare_batch(df, feature_cols)
    assert list(X.columns) == feature_cols
    assert len(ids) == len(df)
    assert (ids == df["SK_ID_CURR"].reset_index(drop=True)).all()


def test_prepare_batch_synthesizes_ids_when_absent():
    df = _sample_frame().drop(columns=["SK_ID_CURR"])
    feature_cols = list(encode_for_model(clean_frame(df)).columns)
    X, ids = prepare_batch(df, feature_cols)
    assert len(ids) == len(df)
    assert (ids == np.arange(len(df))).all()
