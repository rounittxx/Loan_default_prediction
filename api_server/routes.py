"""HTTP routes — keep handlers small and lean on the service for the work."""
from __future__ import annotations

from datetime import datetime
from typing import Callable

from fastapi import APIRouter, HTTPException

from api_server.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
)
from api_server.service import PredictionService

MAX_BATCH = 10_000

def build_router(get_service: Callable[[], PredictionService]) -> APIRouter:
    """Wire the routes up to a service-getter so tests can swap implementations."""
    router = APIRouter()

    @router.get("/", tags=["General"])
    async def root():
        return {
            "message": "Loan Default Prediction API",
            "version": "1.0.0",
            "docs": "/docs",
        }

    @router.get("/health", response_model=HealthResponse, tags=["General"])
    async def health():
        svc = get_service()
        return HealthResponse(
            status="healthy" if svc.is_ready else "degraded",
            model_loaded=svc.is_ready,
            timestamp=datetime.utcnow().isoformat(),
        )

    @router.post("/predict", response_model=PredictionResponse, tags=["Predictions"])
    async def predict(request: PredictionRequest):
        svc = get_service()
        if not svc.is_ready:
            raise HTTPException(status_code=503, detail="Model not loaded.")
        try:
            return svc.predict(request)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))

    @router.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Predictions"])
    async def predict_batch(request: BatchPredictionRequest):
        svc = get_service()
        if not svc.is_ready:
            raise HTTPException(status_code=503, detail="Model not loaded.")
        if len(request.records) > MAX_BATCH:
            raise HTTPException(
                status_code=400,
                detail=f"Batch size exceeds maximum of {MAX_BATCH:,} records.",
            )
        out = []
        for record in request.records:
            try:
                out.append(svc.predict(record))
            except Exception:

                continue
        return BatchPredictionResponse(predictions=out, total_records=len(out))

    @router.get("/model/info", tags=["Model"])
    async def model_info():
        svc = get_service()
        if not svc.is_ready:
            raise HTTPException(status_code=503, detail="Model not loaded")
        bundle = svc.bundle
        return {
            "model_type": type(bundle.model).__name__,
            "model_loaded": True,
            "scaler_loaded": bundle.scaler is not None,
            "feature_count": len(bundle.feature_names),
            "features": list(bundle.feature_names),
            "performance": bundle.metrics,
            "version": bundle.version,
            "name": bundle.name,
        }

    return router
