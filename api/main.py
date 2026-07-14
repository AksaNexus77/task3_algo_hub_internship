"""
main.py
-------
FastAPI backend serving the trained Customer Churn Prediction model.

Run locally:
    uvicorn api.main:app --reload --port 8002

Endpoints:
    GET  /health          -> service health check
    GET  /model-info       -> best model name + metrics
    POST /predict          -> single prediction (churn probability + label)
    POST /predict-batch    -> batch predictions
"""

import logging
import sys
from pathlib import Path
import json

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config.settings import settings
from src.preprocessing import engineer_features  # noqa: E402

logger = logging.getLogger(__name__)

app = FastAPI(
    title="AlgoHub Task 3 — Customer Churn Prediction API",
    description="Production-style FastAPI service predicting customer churn risk.",
    version="1.0.0",
)

_model = None
_metadata = None


def get_model():
    global _model, _metadata
    if _model is None:
        _model = joblib.load(settings.model_path)
        with open(settings.metadata_path) as f:
            _metadata = json.load(f)
        logger.info("Loaded model: %s", _metadata.get("best_model"))
    return _model, _metadata


class CustomerFeatures(BaseModel):
    tenure_months: float = Field(..., ge=0, le=100)
    monthly_charges: float = Field(..., ge=0, le=300)
    total_charges: float = Field(..., ge=0)
    num_support_calls: int = Field(..., ge=0, le=30)
    contract_type: str
    internet_service: str
    payment_method: str
    paperless_billing: int = Field(..., ge=0, le=1)
    has_partner: int = Field(..., ge=0, le=1)
    has_dependents: int = Field(..., ge=0, le=1)
    senior_citizen: int = Field(..., ge=0, le=1)
    num_add_on_services: int = Field(..., ge=0, le=10)
    satisfaction_score: float = Field(..., ge=0, le=10)
    avg_monthly_usage_gb: float = Field(..., ge=0)
    late_payments_last_year: int = Field(..., ge=0, le=20)


class PredictionResponse(BaseModel):
    churn_probability: float
    churn_prediction: int
    risk_level: str
    model_used: str


def _risk_level(prob: float) -> str:
    if prob < 0.3:
        return "Low"
    elif prob < 0.6:
        return "Medium"
    return "High"


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/model-info")
def model_info():
    _, metadata = get_model()
    return metadata


def _prepare_input(payload: dict) -> pd.DataFrame:
    df = pd.DataFrame([payload])
    df = engineer_features(df)
    return df


@app.post("/predict", response_model=PredictionResponse)
def predict(features: CustomerFeatures):
    model, metadata = get_model()
    try:
        df = _prepare_input(features.model_dump())
        prob = float(model.predict_proba(df)[0, 1])
        pred = int(prob >= 0.5)
        return PredictionResponse(
            churn_probability=round(prob, 4),
            churn_prediction=pred,
            risk_level=_risk_level(prob),
            model_used=metadata["best_model"],
        )
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/predict-batch")
def predict_batch(features_list: List[CustomerFeatures]):
    model, metadata = get_model()
    try:
        df = pd.DataFrame([f.model_dump() for f in features_list])
        df = engineer_features(df)
        probs = model.predict_proba(df)[:, 1]
        return {
            "predictions": [
                {
                    "churn_probability": round(float(p), 4),
                    "churn_prediction": int(p >= 0.5),
                    "risk_level": _risk_level(float(p)),
                }
                for p in probs
            ],
            "model_used": metadata["best_model"],
        }
    except Exception as exc:
        logger.exception("Batch prediction failed")
        raise HTTPException(status_code=400, detail=str(exc))
