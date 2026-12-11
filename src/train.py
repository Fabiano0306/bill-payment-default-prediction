"""Predict late/defaulted bill payments.

Dataset: UCI "Default of Credit Card Clients" (Taiwan, 2005).
The raw file is NOT redistributed in this repository; this script downloads
it from the UCI Machine Learning Repository on first run.

Usage:
    python src/train.py
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
IMAGES_DIR = ROOT / "images"
DATA_URL = (
    "https://archive.ics.uci.edu/static/public/350/"
    "default+of+credit+card+clients.zip"
)
XLS_NAME = "default of credit card clients.xls"
TARGET = "default_next_month"
RANDOM_STATE = 42

# Original cryptic names -> readable names.
# Months run from April to September 2005; September is the most recent.
# PAY_0 is the repayment status in September, PAY_2 in August, etc.
# (there is no PAY_1 in the original file).
RENAME = {
    "LIMIT_BAL": "credit_limit",
    "SEX": "sex",
    "EDUCATION": "education",
    "MARRIAGE": "marital_status",
    "AGE": "age",
    "PAY_0": "payment_status_sep",
    "PAY_2": "payment_status_aug",
    "PAY_3": "payment_status_jul",
    "PAY_4": "payment_status_jun",
    "PAY_5": "payment_status_may",
    "PAY_6": "payment_status_apr",
    "BILL_AMT1": "bill_amount_sep",
    "BILL_AMT2": "bill_amount_aug",
    "BILL_AMT3": "bill_amount_jul",
    "BILL_AMT4": "bill_amount_jun",
    "BILL_AMT5": "bill_amount_may",
    "BILL_AMT6": "bill_amount_apr",
    "PAY_AMT1": "amount_paid_sep",
    "PAY_AMT2": "amount_paid_aug",
    "PAY_AMT3": "amount_paid_jul",
    "PAY_AMT4": "amount_paid_jun",
    "PAY_AMT5": "amount_paid_may",
    "PAY_AMT6": "amount_paid_apr",
    "default payment next month": TARGET,
}
MONTHS = ["apr", "may", "jun", "jul", "aug", "sep"]
STATUS_COLS = [f"payment_status_{m}" for m in MONTHS]
BILL_COLS = [f"bill_amount_{m}" for m in MONTHS]
PAID_COLS = [f"amount_paid_{m}" for m in MONTHS]
CATEGORICAL = ["sex", "education", "marital_status"]


def load_data() -> pd.DataFrame:
    """Download (once) and load the UCI dataset with readable column names."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    xls_path = DATA_DIR / XLS_NAME
    if not xls_path.exists():
        print(f"Dataset not found locally. Downloading from:\n  {DATA_URL}")
        zip_path = DATA_DIR / "default_of_credit_card_clients.zip"
        urlretrieve(DATA_URL, zip_path)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extract(XLS_NAME, DATA_DIR)
    # Row 0 of the spreadsheet holds generic X1..X23/Y labels; real names
    # are on row 1.
    df = pd.read_excel(xls_path, header=1)
    df = df.rename(columns=RENAME).drop(columns=["ID"])
    # Undocumented codes in the original data: education 0/5/6 and
    # marital_status 0 are grouped into the documented "others" category.
    df["education"] = df["education"].replace({0: 4, 5: 4, 6: 4})
    df["marital_status"] = df["marital_status"].replace({0: 3})
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer behavioural features from the six observed months only.

    Everything uses April-September 2005 history; the target is October,
    so there is no leakage from the future.
    """
    df = df.copy()
    # Delay behaviour (status > 0 means payment delayed by that many months;
    # -1 = paid duly, -2 = no consumption).
    df["max_delay_months"] = df[STATUS_COLS].max(axis=1)
    df["mean_delay_status"] = df[STATUS_COLS].mean(axis=1)
    df["months_delayed"] = (df[STATUS_COLS] > 0).sum(axis=1)
    df["delay_trend"] = df["payment_status_sep"] - df["payment_status_apr"]
    # Bill size and trend.
    df["mean_bill_amount"] = df[BILL_COLS].mean(axis=1)
    df["max_bill_amount"] = df[BILL_COLS].max(axis=1)
    df["bill_trend"] = df["bill_amount_sep"] - df["bill_amount_apr"]
    # How much of the bill actually gets paid. The amount paid in month M
    # mostly settles the bill issued in month M-1, hence the shift.
    ratios = []
    for paid_month, bill_month in zip(MONTHS[1:], MONTHS[:-1]):
        ratio = df[f"amount_paid_{paid_month}"] / df[f"bill_amount_{bill_month}"].replace(0, np.nan)
        ratios.append(ratio.clip(0, 2))
    df["mean_payment_ratio"] = pd.concat(ratios, axis=1).mean(axis=1)
    df["payment_ratio_sep"] = ratios[-1]
    df["mean_amount_paid"] = df[PAID_COLS].mean(axis=1)
    # Credit utilization: how much of the limit the bill consumes.
    df["utilization_sep"] = (df["bill_amount_sep"] / df["credit_limit"]).clip(-1, 2)
    df["mean_utilization"] = (df["mean_bill_amount"] / df["credit_limit"]).clip(-1, 2)
    return df


def build_models(numeric: list[str]) -> dict[str, Pipeline]:
    def preprocessor(scale: bool) -> ColumnTransformer:
        num_steps: list = [("imputer", SimpleImputer(strategy="median"))]
        if scale:
            num_steps.append(("scaler", StandardScaler()))
        return ColumnTransformer(
            [
                ("num", Pipeline(num_steps), numeric),
                ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ]
        )

    return {
        "Logistic Regression": Pipeline(
            [
                ("prep", preprocessor(scale=True)),
                (
                    "model",
                    LogisticRegression(
                        class_weight="balanced", max_iter=1000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("prep", preprocessor(scale=False)),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=400, class_weight="balanced_subsample",
                        n_jobs=-1, random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting": Pipeline(
            [
                ("prep", preprocessor(scale=False)),
                ("model", HistGradientBoostingClassifier(random_state=RANDOM_STATE)),
            ]
        ),
    }


def save_charts(df: pd.DataFrame, results: dict, y_test, best_name: str) -> None:
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1) Default rate by most recent repayment status.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    grouped = (
        df.groupby("payment_status_sep")[TARGET].agg(["mean", "count"]).reset_index()
    )
    grouped = grouped[grouped["count"] >= 100]
    sns.barplot(data=grouped, x="payment_status_sep", y="mean", ax=ax, color="#c0392b")
    ax.set_xlabel("Repayment status in September (-2 no use, -1 paid duly, 0 revolving, 1+ months delayed)")
    ax.set_ylabel("Default rate next month")
    ax.set_title("Default rate by most recent repayment status")
    for _, row in grouped.iterrows():
        ax.text(row.name, row["mean"] + 0.01, f"{row['mean']:.0%}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / "default_by_delay_status.png", dpi=150)
    plt.close(fig)

    # 2) Default rate by utilization and payment-ratio quartiles.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    for ax, col, title in [
        (axes[0], "utilization_sep", "Credit utilization (Sep bill / limit)"),
        (axes[1], "mean_payment_ratio", "Mean payment ratio (paid / previous bill)"),
    ]:
        tmp = df[[col, TARGET]].dropna().copy()
        tmp["quartile"] = pd.qcut(tmp[col], 4, duplicates="drop")
        rates = tmp.groupby("quartile", observed=True)[TARGET].mean()
        sns.barplot(x=[str(i) for i in rates.index], y=rates.values, ax=ax, color="#2471a3")
        ax.set_title(title)
        ax.set_xlabel("Quartile")
        ax.tick_params(axis="x", rotation=20)
    axes[0].set_ylabel("Default rate")
    fig.suptitle("Default rate by bill behaviour")
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / "default_by_bill_behaviour.png", dpi=150)
    plt.close(fig)

    # 3) ROC curves.
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for name, res in results.items():
        fpr, tpr, _ = roc_curve(y_test, res["proba"])
        ax.plot(fpr, tpr, label=f"{name} (AUC = {res['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    ax.set_title("ROC curves — test set")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / "roc_curves.png", dpi=150)
    plt.close(fig)

    # 4) Confusion matrix of the best model.
    cm = confusion_matrix(y_test, results[best_name]["pred"])
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", ax=ax,
        xticklabels=["Predicted: pays", "Predicted: defaults"],
        yticklabels=["Actual: pays", "Actual: defaults"],
    )
    ax.set_title(f"Confusion matrix — {best_name} (threshold 0.5)")
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # 5) Random Forest feature importance.
    rf = results["Random Forest"]["pipeline"]
    names = rf.named_steps["prep"].get_feature_names_out()
    importances = pd.Series(rf.named_steps["model"].feature_importances_, index=names)
    top = importances.sort_values(ascending=False).head(15)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    sns.barplot(x=top.values, y=[n.split("__", 1)[-1] for n in top.index], ax=ax, color="#1e8449")
    ax.set_xlabel("Importance")
    ax.set_title("Top 15 features — Random Forest")
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)

    # 6) Risk deciles: predicted probability vs actual default rate.
    deciles = results[best_name]["deciles"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=deciles, x="decile", y="actual_default_rate", ax=ax, color="#7d3c98")
    ax.set_xlabel(f"Predicted-risk decile ({best_name}, 1 = lowest risk)")
    ax.set_ylabel("Actual default rate")
    ax.set_title("Actual default rate by predicted-risk decile (test set)")
    for i, rate in enumerate(deciles["actual_default_rate"]):
        ax.text(i, rate + 0.01, f"{rate:.0%}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / "risk_deciles.png", dpi=150)
    plt.close(fig)


def main() -> None:
    df = add_features(load_data())
    print(f"Dataset shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Default rate: {df[TARGET].mean():.1%}")

    features = [c for c in df.columns if c != TARGET]
    numeric = [c for c in features if c not in CATEGORICAL]
    X, y = df[features], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows "
          f"(test defaults: {int(y_test.sum())})")

    results: dict[str, dict] = {}
    for name, pipeline in build_models(numeric).items():
        cv = cross_val_score(pipeline, X_train, y_train, cv=5, scoring="roc_auc")
        pipeline.fit(X_train, y_train)
        proba = pipeline.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        results[name] = {
            "pipeline": pipeline,
            "proba": proba,
            "pred": pred,
            "cv_roc_auc": cv.mean(),
            "cv_std": cv.std(),
            "roc_auc": roc_auc_score(y_test, proba),
            "pr_auc": average_precision_score(y_test, proba),
            "recall": recall_score(y_test, pred),
            "precision": precision_score(y_test, pred),
            "f1": f1_score(y_test, pred),
        }

    print("\n=== Results (test set, threshold = 0.5) ===")
    header = f"{'Model':<24}{'CV ROC-AUC':>14}{'ROC-AUC':>10}{'PR-AUC':>9}{'Recall':>9}{'Precision':>11}{'F1':>8}"
    print(header)
    print("-" * len(header))
    for name, r in results.items():
        print(
            f"{name:<24}{r['cv_roc_auc']:.3f}±{r['cv_std']:.3f}   "
            f"{r['roc_auc']:>7.3f}{r['pr_auc']:>9.3f}{r['recall']:>9.3f}"
            f"{r['precision']:>11.3f}{r['f1']:>8.3f}"
        )

    best_name = max(results, key=lambda n: results[n]["cv_roc_auc"])
    print(f"\nBest model by CV ROC-AUC: {best_name}")
    for name, r in results.items():
        cm = confusion_matrix(y_test, r["pred"])
        print(f"\nConfusion matrix — {name} "
              "(rows = actual [pays, defaults], cols = predicted):")
        print(cm)

    # Risk deciles for the best model (reminder prioritization view).
    scored = pd.DataFrame({"proba": results[best_name]["proba"], "actual": y_test.values})
    scored["decile"] = pd.qcut(scored["proba"], 10, labels=range(1, 11))
    deciles = (
        scored.groupby("decile", observed=True)
        .agg(clients=("actual", "size"), actual_default_rate=("actual", "mean"),
             mean_predicted=("proba", "mean"))
        .reset_index()
    )
    results[best_name]["deciles"] = deciles
    print(f"\nRisk deciles — {best_name} (test set):")
    print(deciles.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    top3 = scored[scored["decile"].astype(int) >= 8]
    print(f"\nTop 3 risk deciles hold {top3['actual'].sum():.0f} of "
          f"{int(y_test.sum())} defaults "
          f"({top3['actual'].mean():.1%} default rate vs {y_test.mean():.1%} overall).")

    rf = results["Random Forest"]["pipeline"]
    names = rf.named_steps["prep"].get_feature_names_out()
    importances = pd.Series(rf.named_steps["model"].feature_importances_, index=names)
    print("\nTop 15 Random Forest feature importances:")
    print(importances.sort_values(ascending=False).head(15).to_string(float_format=lambda v: f"{v:.4f}"))

    save_charts(df, results, y_test, best_name)
    print(f"\nCharts saved to {IMAGES_DIR}/")


if __name__ == "__main__":
    main()
