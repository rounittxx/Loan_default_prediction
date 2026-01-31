"""Scoring service — wraps a `ModelBundle` and turns a request into a prediction."""
from __future__ import annotations

from datetime import datetime
from typing import Optional

import numpy as np

from core.model_io import ModelBundle, load_latest_bundle
from ml.scoring import risk_band

from api_server.schemas import PredictionRequest, PredictionResponse

_INPUT_FIELDS = (
    "amt_income_total",
    "amt_credit",
    "amt_annuity",
    "cnt_children",
    "ext_source_2",
    "ext_source_3",
    "age",
    "employ_years",
)

class PredictionService:
    """Holds the loaded bundle. Reload on demand if a new model is saved."""

    def __init__(self, bundle: Optional[ModelBundle] = None) -> None:
        self.bundle = bundle

    @property
    def is_ready(self) -> bool:
        return self.bundle is not None and self.bundle.model is not None

    def reload(self) -> None:
        """Pick up the newest pickle from `models/`. Quiet failure is fine."""
        try:
            self.bundle = load_latest_bundle()
        except Exception:
            self.bundle = None

    def _vectorize(self, request: PredictionRequest) -> np.ndarray:

        values = []
        for name in _INPUT_FIELDS:
            v = getattr(request, name)
            if v is None and name in {"ext_source_2", "ext_source_3"}:
                v = 0.5
            values.append(v)
        return np.array([values], dtype=float)

    def predict(self, request: PredictionRequest) -> PredictionResponse:
        if not self.is_ready:
            raise RuntimeError("Model not loaded — train and save one first.")
        x = self._vectorize(request)
        if self.bundle.scaler is not None:
            x = self.bundle.scaler.transform(x)
        proba = float(self.bundle.model.predict_proba(x)[0, 1])
        return PredictionResponse(
            default_probability=proba,
            risk_level=risk_band(proba),
            prediction_timestamp=datetime.utcnow().isoformat(),
        )
