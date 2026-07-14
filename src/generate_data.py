"""
generate_data.py
-----------------
Generates a realistic synthetic customer churn dataset for the
Customer Churn Prediction task (AlgoHub ML Internship - Task 3).

Target: churned (0/1), a binary classification label, modeled after
telecom/subscription-style churn datasets (e.g. Telco Customer Churn).
"""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

RANDOM_SEED = 42


def generate_churn_data(n_samples: int = 4000, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    tenure_months = rng.exponential(24, n_samples).clip(0, 72).round(0)
    monthly_charges = rng.normal(65, 30, n_samples).clip(15, 150)
    total_charges = (tenure_months * monthly_charges * rng.uniform(0.85, 1.05, n_samples)).clip(0, None)
    num_support_calls = rng.poisson(1.8, n_samples).clip(0, 15)
    contract_type = rng.choice(
        ["Month-to-month", "One year", "Two year"], n_samples, p=[0.55, 0.25, 0.20]
    )
    internet_service = rng.choice(["DSL", "Fiber optic", "No"], n_samples, p=[0.35, 0.45, 0.20])
    payment_method = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        n_samples, p=[0.35, 0.2, 0.225, 0.225],
    )
    paperless_billing = rng.choice([0, 1], n_samples, p=[0.4, 0.6])
    has_partner = rng.choice([0, 1], n_samples, p=[0.5, 0.5])
    has_dependents = rng.choice([0, 1], n_samples, p=[0.7, 0.3])
    senior_citizen = rng.choice([0, 1], n_samples, p=[0.84, 0.16])
    num_add_on_services = rng.integers(0, 6, n_samples)  # streaming, security, backup, etc.
    satisfaction_score = rng.normal(6.5, 2.2, n_samples).clip(0, 10)
    avg_monthly_usage_gb = rng.gamma(3, 15, n_samples).clip(0, 500)
    late_payments_last_year = rng.poisson(0.9, n_samples).clip(0, 12)

    contract_risk = pd.Series(contract_type).map(
        {"Month-to-month": 2.2, "One year": 0.3, "Two year": -0.8}
    ).values
    internet_risk = pd.Series(internet_service).map(
        {"Fiber optic": 0.9, "DSL": 0.1, "No": -0.5}
    ).values
    payment_risk = pd.Series(payment_method).map(
        {"Electronic check": 0.8, "Mailed check": 0.0, "Bank transfer": -0.3, "Credit card": -0.3}
    ).values

    # --- Logistic-style churn probability model ---
    logit = (
        -1.4
        + contract_risk
        + internet_risk
        + payment_risk
        + num_support_calls * 0.28
        + late_payments_last_year * 0.35
        + monthly_charges * 0.012
        - tenure_months * 0.045
        - satisfaction_score * 0.30
        - num_add_on_services * 0.15
        + senior_citizen * 0.35
        - has_partner * 0.25
        - has_dependents * 0.20
        + paperless_billing * 0.15
        - np.log1p(avg_monthly_usage_gb) * 0.10
        + (num_support_calls * (1 - has_partner)) * 0.05   # interaction
    )
    prob_churn = 1 / (1 + np.exp(-logit))
    churned = (rng.uniform(0, 1, n_samples) < prob_churn).astype(int)

    df = pd.DataFrame({
        "tenure_months": tenure_months,
        "monthly_charges": monthly_charges.round(2),
        "total_charges": total_charges.round(2),
        "num_support_calls": num_support_calls,
        "contract_type": contract_type,
        "internet_service": internet_service,
        "payment_method": payment_method,
        "paperless_billing": paperless_billing,
        "has_partner": has_partner,
        "has_dependents": has_dependents,
        "senior_citizen": senior_citizen,
        "num_add_on_services": num_add_on_services,
        "satisfaction_score": satisfaction_score.round(2),
        "avg_monthly_usage_gb": avg_monthly_usage_gb.round(1),
        "late_payments_last_year": late_payments_last_year,
        "churned": churned,
    })

    # Inject missing values (realistic messiness)
    for col in ["total_charges", "satisfaction_score", "avg_monthly_usage_gb"]:
        miss_idx = rng.choice(n_samples, size=int(0.02 * n_samples), replace=False)
        df.loc[miss_idx, col] = np.nan

    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    dataset = generate_churn_data()
    dataset.to_csv("data/customer_churn.csv", index=False)
    logger.info("Generated data/customer_churn.csv with shape %s", dataset.shape)
    logger.info("Churn rate: %.2f%%", dataset["churned"].mean() * 100)
