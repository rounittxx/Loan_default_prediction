"""
Lazy probes for libraries we'd like to use but can survive without.

These all add fairly heavy install footprints (xgboost, lightgbm, shap,
imblearn) and Streamlit Cloud sometimes won't have them. Probing once
lets the views show "feature unavailable" messages instead of crashing.
"""
from __future__ import annotations

import importlib
from typing import Any, Optional

def _try_import(name: str) -> Optional[Any]:
    try:
        return importlib.import_module(name)
    except Exception:
        return None

xgb = _try_import("xgboost")
lgb = _try_import("lightgbm")
shap = _try_import("shap")
_imb_oversampling = _try_import("imblearn.over_sampling")
_imb_combine = _try_import("imblearn.combine")

XGBOOST_AVAILABLE = xgb is not None
LIGHTGBM_AVAILABLE = lgb is not None
SHAP_AVAILABLE = shap is not None
IMBLEARN_AVAILABLE = _imb_oversampling is not None and _imb_combine is not None

SMOTE = getattr(_imb_oversampling, "SMOTE", None) if _imb_oversampling else None
SMOTETomek = getattr(_imb_combine, "SMOTETomek", None) if _imb_combine else None
