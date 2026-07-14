"""
eda.py
------
Exploratory Data Analysis for the Customer Churn dataset.
Saves plots to reports/figures/.
"""

import logging
import os

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

logger = logging.getLogger(__name__)
OUT_DIR = "reports/figures"


def run_eda(csv_path: str = "data/customer_churn.csv") -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(csv_path)

    logger.info("Shape: %s", df.shape)
    logger.info("Missing values:\n%s", df.isna().sum()[df.isna().sum() > 0])
    logger.info("Churn rate: %.2f%%", df["churned"].mean() * 100)

    plt.figure(figsize=(5, 4))
    sns.countplot(data=df, x="churned")
    plt.title("Churn Class Balance (0=Stayed, 1=Churned)")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/churn_balance.png", dpi=120)
    plt.close()

    plt.figure(figsize=(9, 7))
    numeric_df = df.select_dtypes(include="number")
    sns.heatmap(numeric_df.corr(), cmap="coolwarm", center=0, annot=False)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/correlation_heatmap.png", dpi=120)
    plt.close()

    plt.figure(figsize=(7, 4))
    sns.boxplot(data=df, x="churned", y="tenure_months")
    plt.title("Tenure by Churn Status")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/tenure_by_churn.png", dpi=120)
    plt.close()

    plt.figure(figsize=(8, 4))
    churn_by_contract = df.groupby("contract_type")["churned"].mean().sort_values(ascending=False)
    churn_by_contract.plot(kind="bar", color="#2E6F95")
    plt.title("Churn Rate by Contract Type")
    plt.ylabel("Churn Rate")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/churn_by_contract.png", dpi=120)
    plt.close()

    logger.info("Saved EDA plots to %s/", OUT_DIR)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    run_eda()
