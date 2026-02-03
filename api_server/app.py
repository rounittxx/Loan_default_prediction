"""FastAPI application factory."""
from __future__ import annotations

import logging
import time

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from api_server.routes import build_router
from api_server.service import PredictionService

logger = logging.getLogger("api")

def create_app() -> FastAPI:
    service = PredictionService()
    service.reload()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logger.info("Starting Loan Default Prediction API")
        service.reload()
        yield
        logger.info("Shutting down")

    app = FastAPI(
        title="Loan Default Prediction API",
        description="Predict default risk. Single + batch endpoints, JSON in / JSON out.",
        version="1.0.0",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        started = time.time()
        response = await call_next(request)
        elapsed = time.time() - started
        logger.info(
            "%s %s -> %s in %.3fs",
            request.method, request.url.path, response.status_code, elapsed,
        )
        return response

    app.include_router(build_router(lambda: service))
    return app
