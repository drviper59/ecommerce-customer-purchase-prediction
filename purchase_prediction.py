"""Train and evaluate a Logistic Regression purchase propensity model.

The preprocessing pipeline is fitted only on the training split. Use
``--help`` for input and output path options.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from model_components import IQRCapper


RANDOM_STATE = 42
TEST_SIZE = 0.20
TARGET = "Purchase"
ID_COLUMN = "Customer_ID"
CATEGORICAL_COLUMNS = [
    "Gender", "Device_Type", "Traffic_Source", "Membership_Type", "Payment_Method"
]


def make_pipeline(numeric_columns: list[str]) -> Pipeline:
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("cap_outliers", IQRCapper()),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", drop="first")),
    ])
    prep = ColumnTransformer([
        ("numeric", numeric, numeric_columns),
        ("categorical", categorical, CATEGORICAL_COLUMNS),
    ])
    return Pipeline([
        ("preprocess", prep),
        ("logistic_regression", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
    ])


def build_eda(data: pd.DataFrame, numeric_columns: list[str], output_dir: Path) -> None:
    eda_dir = output_dir / "eda"
    eda_dir.mkdir(parents=True, exist_ok=True)
    (data.isna().sum().rename("missing_count").to_frame()
     .assign(missing_percent=lambda frame: frame["missing_count"] / len(data) * 100)
     .to_csv(eda_dir / "missing_values.csv"))
    data[numeric_columns + [TARGET]].describe().T.to_csv(eda_dir / "numeric_summary.csv")
    (data.groupby(TARGET).size().rename("count").to_frame()
     .assign(rate=lambda frame: frame["count"] / len(data))
     .to_csv(eda_dir / "target_balance.csv"))

    plt.figure(figsize=(6, 4))
    sns.countplot(data=data, x=TARGET, hue=TARGET, legend=False, palette=["#d96b5f", "#258a70"])
    plt.xticks([0, 1], ["No purchase", "Purchase"])
    plt.title("Purchase outcome balance")
    plt.xlabel("")
    plt.ylabel("Sessions")
    plt.tight_layout()
    plt.savefig(eda_dir / "target_balance.png", dpi=160)
    plt.close()

    rates = []
    for column in CATEGORICAL_COLUMNS:
        part = data.groupby(column, dropna=False)[TARGET].agg(["mean", "count"]).reset_index()
        part.insert(0, "feature", column)
        part = part.rename(columns={column: "category", "mean": "purchase_rate"})
        rates.append(part)
    pd.concat(rates, ignore_index=True).to_csv(eda_dir / "purchase_rate_by_category.csv", index=False)

    corr = data[numeric_columns + [TARGET]].corr(numeric_only=True)
    corr.to_csv(eda_dir / "numeric_correlations.csv")
    plt.figure(figsize=(11, 8))
    sns.heatmap(corr, cmap="vlag", center=0, annot=True, fmt=".2f", annot_kws={"size": 7})
    plt.title("Numeric feature correlations")
    plt.tight_layout()
    plt.savefig(eda_dir / "correlation_heatmap.png", dpi=160)
    plt.close()


def save_model_outputs(model: Pipeline, X_train, X_test, y_train, y_test,
                       data: pd.DataFrame, output_dir: Path) -> dict:
    y_score = model.predict_proba(X_test)[:, 1]
    y_pred = (y_score >= 0.5).astype(int)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_score),
    }
    train_scores = model.predict_proba(X_train)[:, 1]
    train_pred = (train_scores >= 0.5).astype(int)
    train_metrics = {
        "accuracy": accuracy_score(y_train, train_pred),
        "roc_auc": roc_auc_score(y_train, train_scores),
    }
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"split": "test", **metrics}, {"split": "train", **train_metrics}]).to_csv(
        output_dir / "model_metrics.csv", index=False
    )
    (output_dir / "classification_report.txt").write_text(
        classification_report(y_test, y_pred, target_names=["No purchase", "Purchase"], zero_division=0),
        encoding="utf-8",
    )
    pd.DataFrame(cm, index=["actual_no_purchase", "actual_purchase"],
                 columns=["predicted_no_purchase", "predicted_purchase"]).to_csv(
        output_dir / "confusion_matrix.csv"
    )
    plt.figure(figsize=(5.5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["No purchase", "Purchase"], yticklabels=["No purchase", "Purchase"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion matrix (test set)")
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=160)
    plt.close()

    fpr, tpr, _ = roc_curve(y_test, y_score)
    plt.figure(figsize=(5.5, 4.5))
    plt.plot(fpr, tpr, color="#277da1", lw=2, label=f"Logistic Regression (AUC = {metrics['roc_auc']:.3f})")
    plt.plot([0, 1], [0, 1], "--", color="gray", label="Chance")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("ROC curve (test set)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_dir / "roc_curve.png", dpi=160)
    plt.close()

    prep = model.named_steps["preprocess"]
    names = prep.get_feature_names_out()
    names = [name.split("__", 1)[-1] for name in names]
    coefficients = model.named_steps["logistic_regression"].coef_[0]
    coef = pd.DataFrame({"feature": names, "coefficient": coefficients,
                         "odds_ratio": np.exp(np.clip(coefficients, -20, 20))})
    coef["direction"] = np.where(coef.coefficient >= 0, "increases", "decreases")
    coef.reindex(coef.coefficient.abs().sort_values(ascending=False).index).to_csv(
        output_dir / "logistic_regression_coefficients.csv", index=False
    )
    top = coef.reindex(coef.coefficient.abs().sort_values().tail(20).index).sort_values("coefficient")
    plt.figure(figsize=(8, 7))
    colors = np.where(top.coefficient >= 0, "#258a70", "#d96b5f")
    plt.barh(top.feature, top.coefficient, color=colors)
    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel("Coefficient (numeric features standardized)")
    plt.title("Largest Logistic Regression coefficients")
    plt.tight_layout()
    plt.savefig(output_dir / "feature_coefficients.png", dpi=160)
    plt.close()

    test_scores = pd.DataFrame({"row_index": X_test.index, "actual_purchase": y_test.to_numpy(),
                                "purchase_probability": y_score, "predicted_purchase": y_pred})
    if ID_COLUMN in data.columns:
        test_scores.insert(1, ID_COLUMN, data.loc[X_test.index, ID_COLUMN].to_numpy())
    test_scores.sort_values("purchase_probability", ascending=False).to_csv(
        output_dir / "test_customer_scores.csv", index=False
    )
    summary = {
        "dataset_rows": int(len(data)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "purchase_rate": float(data[TARGET].mean()),
        "missing_cells": int(data.isna().sum().sum()),
        "duplicate_rows": int(data.duplicated().sum()),
        "test_metrics": {key: round(float(value), 4) for key, value in metrics.items()},
        "train_metrics": {key: round(float(value), 4) for key, value in train_metrics.items()},
        "confusion_matrix_test": cm.tolist(),
        "decision_threshold": 0.5,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/Ecommerce_Purchase_Prediction_DataSet.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    data = pd.read_csv(args.data)
    required = {TARGET, ID_COLUMN, *CATEGORICAL_COLUMNS}
    missing_columns = required - set(data.columns)
    if missing_columns:
        raise ValueError(f"Required columns missing from dataset: {sorted(missing_columns)}")
    if data[TARGET].isna().any() or set(data[TARGET].dropna().unique()) - {0, 1}:
        raise ValueError("Purchase must be complete and encoded as 0/1.")
    numeric_columns = [column for column in data.select_dtypes(include=np.number).columns
                       if column not in {TARGET}]
    X = data.drop(columns=[ID_COLUMN, TARGET])
    y = data[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    build_eda(data, numeric_columns, args.output)
    model = make_pipeline(numeric_columns)
    model.fit(X_train, y_train)
    summary = save_model_outputs(model, X_train, X_test, y_train, y_test, data, args.output)
    joblib.dump(model, args.output / "purchase_prediction_logreg.joblib")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
