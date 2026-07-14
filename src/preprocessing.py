"""
preprocessing.py
-----------------
Cleaning, feature engineering, and sklearn Pipeline/ColumnTransformer
construction for the Customer Churn Prediction task.
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

NUMERIC_FEATURES = [
    "tenure_months", "monthly_charges", "total_charges", "num_support_calls",
    "paperless_billing", "has_partner", "has_dependents", "senior_citizen",
    "num_add_on_services", "satisfaction_score", "avg_monthly_usage_gb",
    "late_payments_last_year", "charges_per_tenure", "support_call_rate",
]
CATEGORICAL_FEATURES = ["contract_type", "internet_service", "payment_method"]
TARGET = "churned"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features capturing spend intensity and support burden."""
    df = df.copy()
    df["charges_per_tenure"] = df["total_charges"] / (df["tenure_months"] + 1)
    df["support_call_rate"] = df["num_support_calls"] / (df["tenure_months"] + 1)
    return df


def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_pipeline, NUMERIC_FEATURES),
        ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
    ])
    return preprocessor


def load_and_prepare(csv_path: str = "data/customer_churn.csv"):
    df = pd.read_csv(csv_path)
    df = engineer_features(df)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]
    return X, y, df
