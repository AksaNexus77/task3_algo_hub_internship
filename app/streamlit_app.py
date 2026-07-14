"""
streamlit_app.py
-----------------
Interactive Streamlit frontend for the Customer Churn Prediction model.

Run:
    streamlit run app/streamlit_app.py
"""

import sys
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config.settings import settings
from src.preprocessing import engineer_features  # noqa: E402

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="centered")


@st.cache_resource
def load_artifacts():
    model = joblib.load(settings.model_path)
    with open(settings.metadata_path) as f:
        metadata = json.load(f)
    return model, metadata


model, metadata = load_artifacts()

st.title("📉 Customer Churn Predictor")
st.caption(f"AlgoHub Task 3 · Powered by **{metadata['best_model']}** "
           f"(ROC-AUC = {metadata['metrics']['roc_auc']:.3f}, "
           f"F1 = {metadata['metrics']['f1']:.3f})")

with st.form("prediction_form"):
    st.subheader("Customer Profile")
    col1, col2 = st.columns(2)

    with col1:
        tenure_months = st.slider("Tenure (months)", 0, 72, 12)
        monthly_charges = st.number_input("Monthly charges ($)", 15.0, 200.0, 65.0)
        total_charges = st.number_input("Total charges ($)", 0.0, 10000.0, 800.0)
        num_support_calls = st.slider("Support calls", 0, 15, 1)
        late_payments_last_year = st.slider("Late payments (last year)", 0, 12, 0)
        num_add_on_services = st.slider("Add-on services", 0, 5, 2)
        satisfaction_score = st.slider("Satisfaction score (0-10)", 0.0, 10.0, 6.5)
        avg_monthly_usage_gb = st.number_input("Avg monthly usage (GB)", 0.0, 500.0, 45.0)

    with col2:
        contract_type = st.selectbox("Contract type", ["Month-to-month", "One year", "Two year"])
        internet_service = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
        payment_method = st.selectbox(
            "Payment method", ["Electronic check", "Mailed check", "Bank transfer", "Credit card"]
        )
        paperless_billing = st.checkbox("Paperless billing", value=True)
        has_partner = st.checkbox("Has partner")
        has_dependents = st.checkbox("Has dependents")
        senior_citizen = st.checkbox("Senior citizen")

    submitted = st.form_submit_button("Predict Churn Risk", use_container_width=True)

if submitted:
    input_dict = {
        "tenure_months": tenure_months, "monthly_charges": monthly_charges,
        "total_charges": total_charges, "num_support_calls": num_support_calls,
        "contract_type": contract_type, "internet_service": internet_service,
        "payment_method": payment_method, "paperless_billing": int(paperless_billing),
        "has_partner": int(has_partner), "has_dependents": int(has_dependents),
        "senior_citizen": int(senior_citizen), "num_add_on_services": num_add_on_services,
        "satisfaction_score": satisfaction_score, "avg_monthly_usage_gb": avg_monthly_usage_gb,
        "late_payments_last_year": late_payments_last_year,
    }
    df = pd.DataFrame([input_dict])
    df = engineer_features(df)
    prob = float(model.predict_proba(df)[0, 1])
    pred = int(prob >= 0.5)

    if prob < 0.3:
        st.success(f"### ✅ Low Churn Risk — {prob:.1%} probability")
    elif prob < 0.6:
        st.warning(f"### ⚠️ Medium Churn Risk — {prob:.1%} probability")
    else:
        st.error(f"### 🚨 High Churn Risk — {prob:.1%} probability")

    st.caption("This is a model estimate based on synthetic training data — "
               "for demonstration purposes as part of the AlgoHub ML internship task.")

st.divider()
st.subheader("Model Performance")
metrics = metadata["metrics"]
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Accuracy", f"{metrics['accuracy']:.3f}")
c2.metric("Precision", f"{metrics['precision']:.3f}")
c3.metric("Recall", f"{metrics['recall']:.3f}")
c4.metric("F1", f"{metrics['f1']:.3f}")
c5.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")

with st.expander("About this model"):
    st.write(
        "Trained on a synthetic customer churn dataset (~24% churn rate) with 7 candidate "
        "classifiers (Logistic Regression, SVM, Random Forest, Gradient Boosting, XGBoost, "
        "LightGBM, CatBoost), tuned via randomized search with stratified cross-validation "
        "on ROC-AUC. Class imbalance was handled via class weighting."
    )
