from __future__ import annotations

import json
from pathlib import Path
import pickle
from typing import Any

from fastapi import FastAPI
from fastapi.responses import FileResponse
import numpy as np
from pydantic import BaseModel, Field

from src.data import FEATURE_NAMES
from src.train import MODEL_PATH, REPORT_PATH, explain_customer_risk, train_and_select_model

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="ChurnSense ML Lab",
    description="Reproducible SaaS churn prediction pipeline with model comparison & explainability.",
    version="1.0.0",
)

_bundle: dict[str, Any] | None = None
_report: dict[str, Any] | None = None


def _ensure_artifacts() -> tuple[dict[str, Any], dict[str, Any]]:
    global _bundle, _report
    if _bundle is None or _report is None:
        if not MODEL_PATH.exists() or not REPORT_PATH.exists():
            _report = train_and_select_model()
        else:
            _report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        with MODEL_PATH.open("rb") as fh:
            _bundle = pickle.load(fh)
    return _bundle, _report


class CustomerFeatures(BaseModel):
    tenure_months: float = Field(..., ge=0, le=240)
    monthly_spend: float = Field(..., ge=0, le=5000)
    support_tickets_30d: float = Field(..., ge=0, le=50)
    weekly_active_days: float = Field(..., ge=0, le=7)
    payment_failures_90d: float = Field(..., ge=0, le=10)
    feature_adoption_pct: float = Field(..., ge=0, le=100)


@app.get("/api/metrics")
def get_metrics() -> dict[str, Any]:
    _, report = _ensure_artifacts()
    return report


@app.post("/api/predict")
def predict_churn(payload: CustomerFeatures) -> dict[str, Any]:
    bundle, _ = _ensure_artifacts()
    data = payload.model_dump()
    vector = np.array([[data[name] for name in FEATURE_NAMES]], dtype=float)
    prob = float(bundle["model"].predict_proba(vector)[0, 1])
    if prob >= 0.65:
        tier = "high"
    elif prob >= 0.35:
        tier = "medium"
    else:
        tier = "low"
    return {
        "model": bundle["model_name"],
        "churn_probability": round(prob, 4),
        "risk_tier": tier,
        "risk_factors": explain_customer_risk(data),
    }


@app.post("/api/predict/batch")
def predict_churn_batch(payload: list[CustomerFeatures]) -> dict[str, Any]:
    if not payload:
        return {"predictions": [], "count": 0}
    return {
        "predictions": [predict_churn(item) for item in payload],
        "count": len(payload),
    }


@app.get("/")
def serve_dashboard() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")
