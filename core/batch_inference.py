"""
Inference-time preprocessing for batch CSVs uploaded by users.

The training pipeline fits its own imputers / scalers / encoders. At
inference we run the same engineering steps and align the columns to
match what the model was trained on.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from core.preprocessing import clean_frame, encode_for_model

def align_to_training_features(df: pd.DataFrame, feature_cols: Iterable[str]) -> pd.DataFrame:
    """Add zero-filled columns for any features the model expects but the input lacks,
    drop extras, and reorder. Keeps SK_ID_CURR aside if present.
    """
    feature_cols = list(feature_cols)
    out = df.copy()

    for col in set(feature_cols) - set(out.columns):
        out[col] = 0

    keep = [c for c in feature_cols if c in out.columns]
    return out[keep]

def prepare_batch(df_raw: pd.DataFrame, feature_cols: Iterable[str]) -> tuple[pd.DataFrame, pd.Series]:
    """Run the same cleaning + encoding pipeline as training on a CSV upload.

    Returns (X aligned to feature_cols, original SK_ID_CURR series).
    """
    cleaned = clean_frame(df_raw)
    encoded = encode_for_model(cleaned)

    if "SK_ID_CURR" in df_raw.columns:
        ids = df_raw["SK_ID_CURR"].reset_index(drop=True)
    else:
        ids = pd.Series(np.arange(len(df_raw)), name="SK_ID_CURR")

    X = align_to_training_features(encoded, feature_cols)
    return X, ids
