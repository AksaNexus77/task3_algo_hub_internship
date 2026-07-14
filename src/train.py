"""
train.py
--------
End-to-end training pipeline for Customer Churn Prediction (binary
classification):
  1. Load + engineer features
  2. Stratified train/test split
  3. Train multiple candidate classifiers with hyperparameter tuning,
     using class_weight/scale_pos_weight to handle the ~24% churn imbalance
  4. Evaluate on held-out test set (Accuracy, Precision, Recall, F1, ROC-AUC)
  5. Select best model by ROC-AUC, save it + metrics + leaderboard
"""

import json
import logging
import sys
import time
import warnings
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config.settings import settings
from preprocessing import build_preprocessor, load_and_prepare

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)
RANDOM_SEED = settings.random_seed

MODEL_GRID = {
    "LogisticRegression": (
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_SEED),
        {"model__C": [0.01, 0.1, 1.0, 5.0, 10.0]},
    ),
    "SVM": (SVC(probability=True, class_weight="balanced", random_state=RANDOM_SEED), {
        "model__C": [0.5, 1.0, 5.0],
        "model__kernel": ["rbf", "linear"],
    }),
    "RandomForest": (RandomForestClassifier(class_weight="balanced", random_state=RANDOM_SEED), {
        "model__n_estimators": [200, 400, 600],
        "model__max_depth": [None, 8, 14, 20],
        "model__min_samples_split": [2, 5, 10],
        "model__max_features": ["sqrt", 0.6, 1.0],
    }),
    "GradientBoosting": (GradientBoostingClassifier(random_state=RANDOM_SEED), {
        "model__n_estimators": [200, 400],
        "model__learning_rate": [0.01, 0.05, 0.1],
        "model__max_depth": [2, 3, 4],
    }),
    "XGBoost": (XGBClassifier(
        random_state=RANDOM_SEED, eval_metric="logloss", verbosity=0
    ), {
        "model__n_estimators": [300, 500, 800],
        "model__max_depth": [3, 4, 6, 8],
        "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
        "model__subsample": [0.7, 0.85, 1.0],
        "model__colsample_bytree": [0.7, 0.85, 1.0],
        "model__scale_pos_weight": [1, 3],
    }),
    "LightGBM": (LGBMClassifier(random_state=RANDOM_SEED, verbosity=-1, class_weight="balanced"), {
        "model__n_estimators": [300, 500, 800],
        "model__num_leaves": [15, 31, 63],
        "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
        "model__subsample": [0.7, 0.85, 1.0],
    }),
    "CatBoost": (CatBoostClassifier(random_state=RANDOM_SEED, verbose=0, auto_class_weights="Balanced"), {
        "model__depth": [4, 6, 8],
        "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
        "model__iterations": [300, 500, 800],
    }),
}


def run_training(csv_path: str = None, n_iter: int = None, cv: int = None):
    csv_path = csv_path or "data/customer_churn.csv"
    n_iter = n_iter or settings.hyperparam_search_iter
    cv = cv or settings.cv_folds

    X, y, _ = load_and_prepare(csv_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=settings.train_test_split_ratio, random_state=RANDOM_SEED, stratify=y
    )

    preprocessor = build_preprocessor()
    leaderboard = []
    fitted_models = {}

    for name, (estimator, param_dist) in MODEL_GRID.items():
        t0 = time.time()
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])

        search = RandomizedSearchCV(
            pipe, param_distributions=param_dist, n_iter=n_iter,
            scoring="roc_auc", cv=StratifiedKFold(cv, shuffle=True, random_state=RANDOM_SEED),
            random_state=RANDOM_SEED, n_jobs=-1, verbose=0,
        )
        search.fit(X_train, y_train)
        best_pipe = search.best_estimator_
        best_params = search.best_params_

        preds = best_pipe.predict(X_test)
        probs = best_pipe.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds)
        rec = recall_score(y_test, preds)
        f1 = f1_score(y_test, preds)
        auc = roc_auc_score(y_test, probs)
        elapsed = time.time() - t0

        leaderboard.append({
            "model": name, "accuracy": acc, "precision": prec, "recall": rec,
            "f1": f1, "roc_auc": auc, "best_params": best_params,
            "train_seconds": round(elapsed, 1),
        })
        fitted_models[name] = best_pipe
        logger.info("[%s] Acc=%.4f Prec=%.4f Rec=%.4f F1=%.4f AUC=%.4f (%.1fs)",
                     name, acc, prec, rec, f1, auc, elapsed)

    leaderboard_df = pd.DataFrame(leaderboard).sort_values("roc_auc", ascending=False)
    best_name = leaderboard_df.iloc[0]["model"]
    best_model = fitted_models[best_name]

    logger.info("Best model: %s", best_name)
    summary_cols = ["model", "accuracy", "precision", "recall", "f1", "roc_auc"]
    logger.info("\n%s", leaderboard_df[summary_cols].to_string(index=False))

    Path(settings.model_dir).mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, settings.model_path)
    leaderboard_df.to_csv(Path(settings.model_dir) / "leaderboard.csv", index=False)

    with open(settings.metadata_path, "w") as f:
        json.dump({
            "best_model": best_name,
            "features": list(X.columns),
            "churn_rate_train": float(y_train.mean()),
            "metrics": leaderboard_df.iloc[0][["accuracy", "precision", "recall", "f1", "roc_auc"]].to_dict(),
        }, f, indent=2, default=float)

    X_test.to_csv(Path(settings.model_dir) / "X_test.csv", index=False)
    y_test.to_csv(Path(settings.model_dir) / "y_test.csv", index=False)

    return leaderboard_df, best_model, best_name


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    run_training()
