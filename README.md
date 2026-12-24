# ChurnSense ML Lab — End-to-End Churn Prediction & Explainability

[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-blue)](#testing)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A reproducible **Machine Learning & Model Serving** project that generates a synthetic SaaS churn dataset, trains and compares multiple `scikit-learn` classifiers, logs validation metrics and feature importances, and serves predictions with human-readable risk factors through a FastAPI service and interactive simulator UI.

## Pipeline Overview

```mermaid
flowchart LR
    Gen["Synthetic SaaS Data Generator"] --> Train["Train & Compare Models<br/>(LogReg / RF / GBDT)"]
    Train --> Eval["Metrics & Feature Importance"]
    Eval --> Save["Model Artifact + JSON Report"]
    Save --> API["FastAPI /api/predict & /api/metrics"]
    API --> UI["Interactive What-If Dashboard"]
```

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.train
uvicorn src.api:app --reload --port 8001
```

## Testing

```bash
pytest
```

## License

MIT © 2026 Rahul Kumar
