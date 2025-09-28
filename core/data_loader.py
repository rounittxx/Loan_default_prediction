"""
Loads `application_train.csv` from disk, with a few fallbacks for
deployments where the file isn't bundled with the repo.

The Kaggle CSV is ~166MB so we don't ship it. In production we either
read it from the working directory or pull it from a URL stored in
Streamlit secrets (Dropbox direct-link works best; Google Drive's
virus-scan interstitial makes large files painful — see DEPLOYMENT.md).
"""
from __future__ import annotations

import io
import os
import urllib.request
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from core.demo_data import build_demo_frame

LOCAL_CSV = "application_train.csv"
LARGE_FILE_MB_THRESHOLD = 100

def _read_secret(key: str) -> Optional[str]:
    """Look up a value from Streamlit secrets without hard-failing if absent."""
    try:
        import streamlit as st

        if not hasattr(st, "secrets"):
            return None
        try:
            return st.secrets.get(key)
        except Exception:
            try:
                return st.secrets[key]
            except Exception:
                return None
    except Exception:
        return None

def _resolve_gdrive_url(url: str) -> Tuple[str, Optional[str]]:
    """Convert a Google Drive share link into a direct download URL."""
    if "drive.google.com" not in url:
        return url, None
    file_id = None
    if "/file/d/" in url:
        file_id = url.split("/file/d/")[1].split("/")[0]
    elif "id=" in url:
        file_id = url.split("id=")[1].split("&")[0]
    if file_id:
        return f"https://drive.google.com/uc?export=download&id={file_id}&confirm=t", file_id
    return url, None

def _fetch_remote_csv(url: str) -> pd.DataFrame:
    """Pull a CSV from a public URL, handling Google Drive's quirks."""
    direct_url, file_id = _resolve_gdrive_url(url)
    req = urllib.request.Request(direct_url, headers={"User-Agent": "Mozilla/5.0"})
    raw = urllib.request.urlopen(req, timeout=120).read()

    head = raw[:4096].decode("utf-8", errors="ignore").lower()
    if "<html" in head and file_id:
        confirmed = (
            f"https://drive.usercontent.google.com/download?"
            f"id={file_id}&export=download&confirm=t"
        )
        req = urllib.request.Request(confirmed, headers={"User-Agent": "Mozilla/5.0"})
        raw = urllib.request.urlopen(req, timeout=180).read()

    return pd.read_csv(io.BytesIO(raw))

def _sample_large_csv(path: str, n: int, seed: int) -> pd.DataFrame:
    """Reservoir-style sampling that doesn't require loading the full file."""
    rng = np.random.RandomState(seed)
    chunks = []
    collected = 0
    for chunk in pd.read_csv(path, chunksize=50_000):
        if collected >= n:
            break
        take = min(n - collected, len(chunk))
        chunks.append(chunk.sample(n=take, random_state=rng) if take < len(chunk) else chunk)
        collected += take
    if not chunks:
        return pd.DataFrame()
    df = pd.concat(chunks, ignore_index=True)
    return df.sample(n=min(n, len(df)), random_state=seed).reset_index(drop=True)

def load_application_data(
    sample_size: Optional[int] = None,
    random_state: int = 42,
    use_demo: bool = False,
) -> Tuple[Optional[pd.DataFrame], int, bool]:
    """Return (frame, total_rows, was_sampled).

    Strategy: demo flag wins, then a local CSV, then a remote URL from
    secrets. If nothing works we return (None, 0, False) and let the UI
    layer decide how to surface that.
    """
    if use_demo:
        n = sample_size or 5000
        df = build_demo_frame(n_samples=n, random_state=random_state)
        return df, len(df), False

    if os.path.exists(LOCAL_CSV):
        size_mb = os.path.getsize(LOCAL_CSV) / (1024 * 1024)
        if sample_size and size_mb > LARGE_FILE_MB_THRESHOLD:
            df = _sample_large_csv(LOCAL_CSV, sample_size, random_state)
            return df, len(df), True
        df = pd.read_csv(LOCAL_CSV)
        total = len(df)
        if sample_size and total > sample_size:
            df = df.sample(n=sample_size, random_state=random_state).reset_index(drop=True)
            return df, total, True
        return df, total, False

    remote_url = _read_secret("dataset_url")
    if remote_url:
        try:
            df = _fetch_remote_csv(remote_url)
            if "TARGET" not in df.columns:
                return None, 0, False
            return df, len(df), False
        except Exception:
            return None, 0, False

    return None, 0, False
