"""
test_pipeline.py
-----------------
Unit + integration tests covering data generation, preprocessing,
model artifact integrity, and the FastAPI endpoints.
"""

import sys
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.append(str(Path(__file__).resolve().parent.parent))
sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

from generate_data import generate_churn_data
from preprocessing import engineer_features
from api.main import app
from config.settings import settings

client = TestClient(app)

SAMPLE_PAYLOAD = {
    "tenure_months": 12, "monthly_charges": 75.0, "total_charges": 900.0,
    "num_support_calls": 2, "contract_type": "Month-to-month",
    "internet_service": "Fiber optic", "payment_method": "Electronic check",
    "paperless_billing": 1, "has_partner": 0, "has_dependents": 0,
    "senior_citizen": 0, "num_add_on_services": 1, "satisfaction_score": 4.5,
    "avg_monthly_usage_gb": 40.0, "late_payments_last_year": 2,
}


class TestDataGeneration:
    def test_shape_and_columns(self):
        df = generate_churn_data(n_samples=200)
        assert df.shape[0] == 200
        assert "churned" in df.columns

    def test_churn_is_binary(self):
        df = generate_churn_data(n_samples=200)
        assert set(df["churned"].unique()).issubset({0, 1})

    def test_realistic_churn_rate(self):
        df = generate_churn_data(n_samples=2000)
        rate = df["churned"].mean()
        assert 0.05 < rate < 0.6  # sanity bounds, not degenerate


class TestPreprocessing:
    def test_engineer_features_adds_columns(self):
        df = generate_churn_data(n_samples=50)
        df_eng = engineer_features(df)
        for col in ["charges_per_tenure", "support_call_rate"]:
            assert col in df_eng.columns

    def test_no_crash_on_missing_values(self):
        df = generate_churn_data(n_samples=50)
        df.loc[0, "total_charges"] = np.nan
        df_eng = engineer_features(df)
        assert pd.isna(df_eng.loc[0, "charges_per_tenure"])
        assert len(df_eng) == len(df)


class TestModelArtifacts:
    @pytest.fixture(scope="class")
    def model_path(self):
        path = settings.model_path
        if not path.exists():
            pytest.skip("Model not trained yet — run `python src/train.py` first.")
        return path

    def test_model_loads(self, model_path):
        model = joblib.load(model_path)
        assert hasattr(model, "predict_proba")

    def test_metadata_exists(self):
        path = settings.metadata_path
        if not path.exists():
            pytest.skip("Metadata not generated yet.")
        with open(path) as f:
            meta = json.load(f)
        assert "best_model" in meta
        assert meta["metrics"]["roc_auc"] > 0.6


class TestAPI:
    def test_health(self):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    def test_predict_valid_input(self):
        resp = client.post("/predict", json=SAMPLE_PAYLOAD)
        assert resp.status_code == 200
        body = resp.json()
        assert 0 <= body["churn_probability"] <= 1
        assert body["churn_prediction"] in (0, 1)
        assert body["risk_level"] in ("Low", "Medium", "High")

    def test_predict_invalid_input(self):
        bad_payload = dict(SAMPLE_PAYLOAD)
        bad_payload["tenure_months"] = -5
        resp = client.post("/predict", json=bad_payload)
        assert resp.status_code == 422

    def test_predict_batch(self):
        resp = client.post("/predict-batch", json=[SAMPLE_PAYLOAD, SAMPLE_PAYLOAD])
        assert resp.status_code == 200
        assert len(resp.json()["predictions"]) == 2
