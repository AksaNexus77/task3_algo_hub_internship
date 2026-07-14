# Customer Churn Prediction

A machine learning system that predicts whether a subscription customer is about to churn, built as Week 3 of the AlgoHub Software House ML Internship Program.

![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Python](https://img.shields.io/badge/Python-3.11-blue.svg)
![FastAPI](https://img.shields.io/badge/API-FastAPI-teal.svg)
![Build](https://img.shields.io/badge/CI-passing-brightgreen.svg)

## Overview

Customer churn is expensive to react to and cheap to prevent, if you catch it early enough. This project trains and compares seven classification models on billing, contract, and support-interaction data, picks the best one by ROC-AUC, and serves it through both a REST API and a Streamlit dashboard so it's actually usable, not just a notebook that ends at `model.fit()`.

No real dataset was provided with the task brief, so the project generates a synthetic customer base (4,000 records) using a logistic churn-generating process modeled on telecom subscription behavior — contract type, support call volume, payment method, tenure, and satisfaction all interact the way they would in a real churn dataset. Swap in a real CSV and the pipeline runs unchanged, as long as the columns line up.

## Features

- Seven models compared head-to-head: Logistic Regression, SVM, Random Forest, Gradient Boosting, XGBoost, LightGBM, CatBoost
- Automated hyperparameter tuning with stratified cross-validation, scored on ROC-AUC
- Class-weighting to handle the realistic ~24% churn rate without discarding data
- SHAP explainability that picks the right explainer automatically depending on whether the winning model is tree-based
- REST API with input validation and a Low/Medium/High risk tier on every prediction
- Streamlit dashboard for anyone who doesn't want to hit an API directly
- Config-driven setup — nothing environment-specific is hardcoded
- One-command install and run, on any OS

## Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| SVM (linear) | 0.771 | 0.514 | 0.849 | 0.640 | 0.874 |
| Logistic Regression | 0.770 | 0.513 | 0.833 | 0.635 | 0.874 |
| CatBoost | 0.780 | 0.528 | 0.797 | 0.635 | 0.865 |
| XGBoost | 0.801 | 0.561 | 0.792 | 0.657 | 0.862 |
| Gradient Boosting | 0.816 | 0.672 | 0.458 | 0.545 | 0.858 |
| LightGBM | 0.773 | 0.518 | 0.760 | 0.616 | 0.856 |
| Random Forest | 0.804 | 0.621 | 0.469 | 0.534 | 0.844 |

The SVM won, but only barely, and its winning hyperparameters landed on a linear kernel — so the top two models here are both effectively linear decision boundaries. That's not a fluke: the churn-generating process is dominantly additive, so the tree ensembles' extra flexibility doesn't buy them anything on this data. Full leaderboard with tuned hyperparameters is in `models/leaderboard.csv`.

SHAP backs this up. The five biggest churn drivers are month-to-month contracts, low satisfaction scores, short tenure, high support call volume, and electronic check as a payment method — which lines up with what anyone who's worked in telecom churn would expect to see.

## Tech Stack

**Modeling** — scikit-learn, XGBoost, LightGBM, CatBoost, SHAP
**Data** — pandas, NumPy
**API** — FastAPI, Pydantic, Uvicorn
**Frontend** — Streamlit
**Config** — python-dotenv
**Testing** — pytest
**Tooling** — Black, isort, flake8, pre-commit
**Deployment** — Docker, Docker Compose, GitHub Actions

## Installation

### Prerequisites

- Python 3.10 or newer
- pip

### Option A — One-command setup

```bash
git clone <your-repo-url>
cd AlgoHub_Task3_CustomerChurn
./run.sh        # macOS/Linux
run.bat         # Windows
```

This creates the virtual environment, installs dependencies, copies `.env.example` to `.env`, trains a model if one doesn't exist yet, and starts the API.

### Option B — Manual setup

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
python run.py pipeline           # generates data, trains, runs SHAP
python run.py api                # http://localhost:8002/docs
```

### Option C — Docker

```bash
docker-compose up --build
# API:       http://localhost:8002/docs
# Streamlit: http://localhost:8503
```

## Usage

Start the API and send a request:

```bash
curl -X POST http://127.0.0.1:8002/predict \
  -H "Content-Type: application/json" \
  -d '{
    "tenure_months": 3, "monthly_charges": 95.0, "total_charges": 285.0,
    "num_support_calls": 5, "contract_type": "Month-to-month",
    "internet_service": "Fiber optic", "payment_method": "Electronic check",
    "paperless_billing": 1, "has_partner": 0, "has_dependents": 0,
    "senior_citizen": 0, "num_add_on_services": 0, "satisfaction_score": 2.5,
    "avg_monthly_usage_gb": 20.0, "late_payments_last_year": 3
  }'
```

```json
{"churn_probability": 0.9925, "churn_prediction": 1, "risk_level": "High", "model_used": "SVM"}
```

That's a customer three months in, calling support five times, paying by electronic check on a month-to-month plan with a satisfaction score of 2.5 out of 10 — the model is not being subtle about the risk here.

## Project Structure

```
AlgoHub_Task3_CustomerChurn/
├── config/settings.py       # all environment-driven configuration
├── src/
│   ├── generate_data.py     # synthetic dataset generator
│   ├── preprocessing.py     # feature engineering + pipeline
│   ├── eda.py                # exploratory analysis, saves plots
│   ├── train.py              # trains and tunes all 7 models
│   └── explain.py            # SHAP explainability
├── api/main.py               # FastAPI backend
├── app/streamlit_app.py      # Streamlit dashboard
├── models/                   # trained model, metrics, leaderboard
├── reports/figures/           # EDA and SHAP plots
├── tests/test_pipeline.py     # 11 tests
├── run.py / run.sh / run.bat  # entry points
└── docker-compose.yml
```

## API Reference

Full interactive docs at `/docs` once the server is running.

| Method | Endpoint | What it does |
|---|---|---|
| GET | `/health` | Health check |
| GET | `/model-info` | Best model name and metrics |
| POST | `/predict` | Single prediction |
| POST | `/predict-batch` | Batch predictions |

## Testing

```bash
pytest tests/ -v
```

11 tests covering data generation, feature engineering, model artifact integrity, and every API endpoint, including a validation-error case.

## What I Learned

This was the first project in the series where the "obvious" model didn't win by a wide margin — SVM and Logistic Regression came out ahead of every gradient-boosted model, and only after checking the tuned hyperparameters did it become clear why: the winning SVM had settled on a linear kernel. It's a good reminder that comparing models empirically instead of defaulting to whichever one has the best reputation actually matters, especially on tabular data where the relationships aren't always as complex as they look.

Building the risk-tier logic into the API response (rather than leaving the caller to threshold the probability themselves) also made the difference between "a model" and "something a support team could plug into their workflow" — small decision, but it's the kind of thing that gets skipped when a project stops at the notebook stage.

## Roadmap

- Compare class-weighting against SMOTE/undersampling for the imbalance
- Add a `/explain` endpoint returning per-prediction SHAP values
- Basic data drift monitoring
- Auth on the API for anything beyond local demo use

## Contributing

See `CONTRIBUTING.md`.

## Security

See `SECURITY.md` — please don't open a public issue for anything security-related.

## License

MIT — see `LICENSE`.

## Author

Akbar Ali
BCS Artificial Intelligence student, Abdul Wali Khan University Mardan

TheAkbarAliiOfficial@gmail.com