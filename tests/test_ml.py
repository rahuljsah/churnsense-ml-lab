from fastapi.testclient import TestClient

from src.api import app
from src.train import train_and_select_model

client = TestClient(app)


def test_training_pipeline_produces_strong_roc_auc():
    report = train_and_select_model(n_samples=600, seed=7)
    best = report["best_model"]
    assert best in report["models"]
    assert report["models"][best]["roc_auc"] > 0.75
    assert sum(report["feature_importance"].values()) > 0.99


def test_predict_endpoint_distinguishes_high_and_low_risk():
    high = client.post(
        "/api/predict",
        json={
            "tenure_months": 2,
            "monthly_spend": 240,
            "support_tickets_30d": 6,
            "weekly_active_days": 0.5,
            "payment_failures_90d": 2,
            "feature_adoption_pct": 18,
        },
    )
    low = client.post(
        "/api/predict",
        json={
            "tenure_months": 48,
            "monthly_spend": 89,
            "support_tickets_30d": 0,
            "weekly_active_days": 6.5,
            "payment_failures_90d": 0,
            "feature_adoption_pct": 90,
        },
    )
    assert high.status_code == 200
    assert low.status_code == 200
    assert high.json()["churn_probability"] > low.json()["churn_probability"]
