"""Pydantic models — the contract between callers and the predict endpoints."""
from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field

class PredictionRequest(BaseModel):
    """Single applicant. Field names mirror the underlying CSV columns where possible."""

    amt_income_total: float = Field(..., gt=0, description="Total income (positive).")
    amt_credit: float = Field(..., gt=0, description="Credit amount (positive).")
    amt_annuity: float = Field(..., ge=0, description="Annuity amount.")
    cnt_children: int = Field(0, ge=0, le=20)
    ext_source_2: Optional[float] = Field(None, ge=0.0, le=1.0)
    ext_source_3: Optional[float] = Field(None, ge=0.0, le=1.0)
    age: float = Field(..., ge=18, le=100, description="Age in years.")
    employ_years: float = Field(0.0, ge=0, le=50)

class BatchPredictionRequest(BaseModel):
    """Up to 10,000 applicants in one call — the route enforces the limit."""

    records: List[PredictionRequest]

class PredictionResponse(BaseModel):
    default_probability: float = Field(..., ge=0.0, le=1.0)
    risk_level: str
    prediction_timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat())

class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]
    total_records: int

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    timestamp: str
