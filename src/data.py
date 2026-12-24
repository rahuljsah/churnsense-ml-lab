from __future__ import annotations

import numpy as np

FEATURE_NAMES = [
    "tenure_months",
    "monthly_spend",
    "support_tickets_30d",
    "weekly_active_days",
    "payment_failures_90d",
    "feature_adoption_pct",
]


def generate_churn_dataset(
    n_samples: int = 1200,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a reproducible synthetic SaaS customer churn dataset."""
    rng = np.random.default_rng(seed)

    tenure_months = rng.integers(1, 60, size=n_samples).astype(float)
    monthly_spend = rng.uniform(19.0, 299.0, size=n_samples)
    support_tickets_30d = rng.poisson(1.6, size=n_samples).astype(float)
    weekly_active_days = np.clip(rng.normal(4.2, 1.8, size=n_samples), 0.0, 7.0)
    payment_failures_90d = rng.binomial(3, 0.16, size=n_samples).astype(float)
    feature_adoption_pct = np.clip(rng.normal(58.0, 22.0, size=n_samples), 5.0, 100.0)

    X = np.column_stack([
        tenure_months,
        monthly_spend,
        support_tickets_30d,
        weekly_active_days,
        payment_failures_90d,
        feature_adoption_pct,
    ])

    logit = (
        2.3
        - 0.055 * tenure_months
        + 0.004 * monthly_spend
        + 0.62 * support_tickets_30d
        - 0.52 * weekly_active_days
        + 1.05 * payment_failures_90d
        - 0.032 * feature_adoption_pct
        + rng.normal(0.0, 0.55, size=n_samples)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    y = (prob >= 0.5).astype(int)
    return X, y
