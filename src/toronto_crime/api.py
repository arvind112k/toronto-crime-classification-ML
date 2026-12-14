"""FastAPI inference service for Toronto Crime Classification."""

from __future__ import annotations

from contextlib import asynccontextmanager
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query

from src.toronto_crime.config import DEFAULT_MODEL_PATH
from src.toronto_crime.predict import load_model_bundle, predict_incidents
from src.toronto_crime.schemas import (
    BatchPredictionRequest,
    CrimeIncidentInput,
    PredictionResponse,
)

_STATE: dict[str, Any] = {"bundle": None, "model_path": None}


def get_model_path() -> Path:
    return Path(os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH)))


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = get_model_path()
    if model_path.exists():
        _STATE["bundle"] = load_model_bundle(model_path)
        _STATE["model_path"] = str(model_path)
    yield
    _STATE["bundle"] = None


app = FastAPI(
    title="Toronto Crime Classification API",
    version="0.2.0",
    description="Predicts Toronto Major Crime Indicators (MCI_CATEGORY) with calibrated probabilities and SHAP explanations.",
    lifespan=lifespan,
)


def _ensure_bundle() -> dict[str, Any]:
    if _STATE["bundle"] is None:
        model_path = get_model_path()
        if not model_path.exists():
            raise HTTPException(
                status_code=503,
                detail=f"Model artifact not loaded and not found at '{model_path}'. Train a model first.",
            )
        _STATE["bundle"] = load_model_bundle(model_path)
        _STATE["model_path"] = str(model_path)
    return _STATE["bundle"]


@app.get("/health")
def health() -> dict[str, Any]:
    """Service health and loaded model metadata."""
    bundle = _STATE.get("bundle")
    if bundle is None:
        model_path = get_model_path()
        if model_path.exists():
            bundle = load_model_bundle(model_path)
            _STATE["bundle"] = bundle
            _STATE["model_path"] = str(model_path)

    return {
        "status": "ok" if bundle is not None else "degraded",
        "model_loaded": bundle is not None,
        "model_version": bundle.get("model_version") if bundle else None,
        "model_name": bundle.get("model_name") if bundle else None,
        "model_path": _STATE.get("model_path") or str(get_model_path()),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(
    payload: CrimeIncidentInput,
    include_shap: bool = Query(default=False, description="Include top SHAP feature contributions"),
) -> PredictionResponse:
    """Predict MCI_CATEGORY for a single reported incident."""
    bundle = _ensure_bundle()
    return predict_incidents(payload, bundle=bundle, include_shap=include_shap)[0]


@app.post("/predict/batch", response_model=list[PredictionResponse])
def predict_batch(payload: BatchPredictionRequest) -> list[PredictionResponse]:
    """Predict MCI_CATEGORY for a batch of reported incidents."""
    bundle = _ensure_bundle()
    return predict_incidents(
        payload.records,
        bundle=bundle,
        include_shap=payload.include_shap,
    )
