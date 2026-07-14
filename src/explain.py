"""
explain.py
----------
SHAP explainability for the best trained churn classifier.
Handles both tree-based models (TreeExplainer) and other model types
(model-agnostic Explainer) automatically.
"""

import logging
import os

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)
OUT_DIR = "reports/figures"
TREE_MODELS = ("RandomForestClassifier", "GradientBoostingClassifier",
               "XGBClassifier", "LGBMClassifier", "CatBoostClassifier")


def run_shap_analysis() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)

    pipe = joblib.load("models/best_model.joblib")
    X_test = pd.read_csv("models/X_test.csv")

    preprocessor = pipe.named_steps["preprocessor"]
    model = pipe.named_steps["model"]

    X_test_transformed = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out()

    model_type = type(model).__name__
    # SVM/kernel models are expensive to query repeatedly for SHAP, so use a
    # smaller sample; tree models can handle the full 300-row sample fast.
    sample_size = 300 if model_type in TREE_MODELS else 80
    sample = X_test_transformed[:sample_size]
    if hasattr(sample, "toarray"):
        sample = sample.toarray()

    if model_type in TREE_MODELS:
        explainer = shap.TreeExplainer(model)
        raw_shap = explainer.shap_values(sample)
        # Binary classifiers may return a list [class0, class1] or a single array
        shap_values = raw_shap[1] if isinstance(raw_shap, list) else raw_shap
    else:
        background = sample[:30]
        explainer = shap.Explainer(lambda x: model.predict_proba(x)[:, 1], background)
        shap_values = explainer(sample).values

    plt.figure()
    shap.summary_plot(shap_values, sample, feature_names=feature_names, show=False)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/shap_summary.png", dpi=120, bbox_inches="tight")
    plt.close()

    plt.figure()
    shap.summary_plot(shap_values, sample, feature_names=feature_names, plot_type="bar", show=False)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/shap_importance_bar.png", dpi=120, bbox_inches="tight")
    plt.close()

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    importance_df = pd.DataFrame({
        "feature": feature_names, "mean_abs_shap": mean_abs_shap
    }).sort_values("mean_abs_shap", ascending=False)
    importance_df.to_csv("models/shap_feature_importance.csv", index=False)

    logger.info("Model type: %s", model_type)
    logger.info("Top 10 features by SHAP importance:\n%s", importance_df.head(10).to_string(index=False))
    logger.info("Saved SHAP plots to %s/", OUT_DIR)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    run_shap_analysis()
