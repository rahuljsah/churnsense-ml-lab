from __future__ import annotations

import json
from pathlib import Path
import pickle
from typing import Any

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data import FEATURE_NAMES, generate_churn_dataset

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "best_model.pkl"
REPORT_PATH = ARTIFACTS_DIR / "metrics_report.json"


def _evaluate(model: Any, X_test: np.ndarray, y_test: np.ndarray) -> dict[str, float]:
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
    }


def _extract_feature_importance(model: Any) -> dict[str, float]:
    if hasattr(model, "feature_importances_"):
        weights = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "named_steps") and "clf" in model.named_steps:
        weights = np.abs(np.asarray(model.named_steps["clf"].coef_[0], dtype=float))
    else:
        weights = np.ones(len(FEATURE_NAMES), dtype=float)
    total = float(weights.sum()) or 1.0
    normalized = weights / total
    return {
        name: round(float(score), 4)
        for name, score in sorted(zip(FEATURE_NAMES, normalized), key=lambda kv: kv[1], reverse=True)
    }


def train_and_select_model(n_samples: int = 1200, seed: int = 42) -> dict[str, Any]:
    X, y = generate_churn_dataset(n_samples=n_samples, seed=seed)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=seed, stratify=y
    )

    candidates: dict[str, Any] = {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=500, random_state=seed)),
        ]),
        "random_forest": RandomForestClassifier(
            n_estimators=160, max_depth=8, random_state=seed
        ),
        "gradient_boosting": GradientBoostingClassifier(random_state=seed),
    }

    results: dict[str, dict[str, float]] = {}
    best_name = ""
    best_score = -1.0
    best_model: Any = None

    for name, model in candidates.items():
        model.fit(X_train, y_train)
        metrics = _evaluate(model, X_test, y_test)
        results[name] = metrics
        if metrics["roc_auc"] > best_score:
            best_score = metrics["roc_auc"]
            best_name = name
            best_model = model

    feature_baselines = {
        name: round(float(np.mean(X_train[:, idx])), 2)
        for idx, name in enumerate(FEATURE_NAMES)
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    with MODEL_PATH.open("wb") as fh:
        pickle.dump(
            {
                "model_name": best_name,
                "model": best_model,
                "baselines": feature_baselines,
                "feature_names": FEATURE_NAMES,
            },
            fh,
        )

    report = {
        "best_model": best_name,
        "dataset_samples": n_samples,
        "churn_rate": round(float(y.mean()), 4),
        "models": results,
        "feature_importance": _extract_feature_importance(best_model),
        "feature_baselines": feature_baselines,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def explain_customer_risk(features: dict[str, float]) -> list[str]:
    factors: list[str] = []
    if features["payment_failures_90d"] >= 1:
        factors.append("Recent payment failures increase involuntary churn risk.")
    if features["support_tickets_30d"] >= 3:
        factors.append("Elevated support ticket volume signals product friction.")
    if features["weekly_active_days"] < 2.5:
        factors.append("Low weekly engagement indicates weak habit formation.")
    if features["feature_adoption_pct"] < 40:
        factors.append("Low feature adoption limits perceived platform value.")
    if features["tenure_months"] < 6:
        factors.append("New customers within their first 6 months churn more frequently.")
    if not factors:
        factors.append("Strong engagement and healthy account activity reduce churn risk.")
    return factors


if __name__ == "__main__":
    summary = train_and_select_model()
    print(json.dumps(summary, indent=2))
