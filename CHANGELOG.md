# Changelog

All notable changes to this project are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [1.1.0] - 2026-07-13

### Added
- Retrofitted the project to a production-grade standard, matching Task 4:
  - Centralized, env-driven configuration module (`config/settings.py`,
    backed by `.env.example`) — no more hardcoded paths or ports.
  - `run.py` single entry point (`pipeline` / `api` / `app` / `test`
    subcommands), plus `run.sh` / `run.bat` / `Makefile` for one-command
    setup on any OS.
  - VS Code auto-run configuration (`.vscode/tasks.json`, `launch.json`,
    `settings.json`).
  - `pyproject.toml`, `.pre-commit-config.yaml`, `.editorconfig` for
    consistent tooling (Black, isort, flake8).
  - `requirements.txt` / `requirements-dev.txt` split.
  - Proper Python packages (`__init__.py` in `src/`, `api/`, `app/`,
    `tests/`, `config/`) so all imports resolve cleanly regardless of
    working directory.
  - Logging (via the standard `logging` module) throughout `src/`, `api/`,
    replacing ad-hoc `print()` calls.
  - `LICENSE` (MIT), `CONTRIBUTING.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`.
- No changes to the trained model, dataset, or evaluation metrics — this
  release is purely a code-quality and tooling upgrade.

## [1.0.0] - 2026-07-12

### Added
- Synthetic customer churn dataset generator (`src/generate_data.py`) with
  logistic-style churn process, missing values, and a realistic ~24% churn
  rate.
- Feature engineering: charges-per-tenure, support-call-rate
  (`src/preprocessing.py`).
- EDA module producing 4 diagnostic plots (`src/eda.py`).
- Training pipeline comparing 7 classifiers with `RandomizedSearchCV`
  tuning, stratified cross-validation, and ROC-AUC based model selection
  (`src/train.py`).
- SHAP explainability with automatic tree/non-tree explainer selection
  (`src/explain.py`).
- FastAPI backend with `/predict`, `/predict-batch`, `/model-info`,
  `/health` endpoints (`api/main.py`).
- Streamlit interactive frontend (`app/streamlit_app.py`).
- 11-test pytest suite covering data generation, preprocessing, model
  artifacts, and API endpoints (`tests/test_pipeline.py`).
- Docker and Docker Compose support for API + Streamlit.
- GitHub Actions CI workflow.
