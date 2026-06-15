"""Train and persist the CreditLens AI models."""

from __future__ import annotations

import json
import os
from pathlib import Path

import joblib

os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".matplotlib"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data_generation import FEATURE_COLUMNS, FEATURE_LABELS, generate_synthetic_credit_data


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
ASSET_DIR = ROOT / "assets"


def _metrics(y_true, y_pred, y_score) -> dict[str, float | list[list[int]]]:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 3),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 3),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 3),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 3),
        "roc_auc": round(float(roc_auc_score(y_true, y_score)), 3),
        "confusion_matrix": confusion_matrix(y_true, y_pred).astype(int).tolist(),
    }


def _feature_stats(frame: pd.DataFrame, logistic_model, forest_model) -> dict:
    logistic = logistic_model.named_steps["logisticregression"]
    scaler = logistic_model.named_steps["standardscaler"]
    scaled_coef = logistic.coef_[0] / scaler.scale_
    importances = forest_model.feature_importances_

    stats = {}
    for feature, coef, importance in zip(FEATURE_COLUMNS, scaled_coef, importances):
        series = frame[feature]
        stats[feature] = {
            "label": FEATURE_LABELS[feature],
            "mean": round(float(series.mean()), 4),
            "std": round(float(series.std(ddof=0)), 4),
            "p10": round(float(series.quantile(0.10)), 4),
            "p90": round(float(series.quantile(0.90)), 4),
            "logistic_coefficient": round(float(coef), 8),
            "random_forest_importance": round(float(importance), 8),
        }
    return stats


def _plot_model_comparison(metrics: dict) -> None:
    display_metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    labels = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    logistic_values = [metrics["logistic_regression"][key] for key in display_metrics]
    forest_values = [metrics["random_forest"][key] for key in display_metrics]

    x_positions = range(len(display_metrics))
    width = 0.36

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ax.bar([x - width / 2 for x in x_positions], logistic_values, width, label="Logistic Regression", color="#2563eb")
    ax.bar([x + width / 2 for x in x_positions], forest_values, width, label="Random Forest", color="#0f766e")
    ax.set_xticks(list(x_positions), labels)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Model Performance on Synthetic Test Set")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(ASSET_DIR / "model_comparison.png", dpi=180)
    plt.close(fig)


def _plot_architecture() -> None:
    fig, ax = plt.subplots(figsize=(11, 5.4))
    ax.axis("off")

    boxes = [
        ("User Inputs", 0.05, 0.58, "#dbeafe"),
        ("Validation Layer", 0.24, 0.58, "#ecfeff"),
        ("Feature Vector", 0.43, 0.58, "#fef3c7"),
        ("Logistic Regression", 0.62, 0.74, "#e0e7ff"),
        ("Random Forest", 0.62, 0.42, "#ccfbf1"),
        ("Risk Decision + Explanation", 0.81, 0.58, "#dcfce7"),
    ]

    for label, x, y, color in boxes:
        ax.add_patch(
            plt.Rectangle((x, y), 0.15, 0.17, facecolor=color, edgecolor="#334155", linewidth=1.5)
        )
        ax.text(x + 0.075, y + 0.085, label, ha="center", va="center", fontsize=10, weight="bold")

    arrows = [
        ((0.20, 0.665), (0.24, 0.665)),
        ((0.39, 0.665), (0.43, 0.665)),
        ((0.58, 0.665), (0.62, 0.825)),
        ((0.58, 0.665), (0.62, 0.505)),
        ((0.77, 0.825), (0.81, 0.665)),
        ((0.77, 0.505), (0.81, 0.665)),
    ]
    for start, end in arrows:
        ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "lw": 1.8, "color": "#334155"})

    ax.text(
        0.5,
        0.19,
        "Synthetic training data is used for prototype evaluation only. Real lending deployment would require representative data, governance review, and calibration.",
        ha="center",
        va="center",
        fontsize=10,
        color="#475569",
    )
    fig.tight_layout()
    fig.savefig(ASSET_DIR / "architecture.png", dpi=180)
    plt.close(fig)


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)
    ASSET_DIR.mkdir(exist_ok=True)

    data_path = DATA_DIR / "credit_data_synthetic.csv"
    frame = generate_synthetic_credit_data(n_samples=3000, random_state=5557)
    frame.to_csv(data_path, index=False)

    x = frame[FEATURE_COLUMNS]
    y = frame["default_risk"]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=5557, stratify=y
    )

    logistic_model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1200, class_weight="balanced", random_state=5557),
    )
    forest_model = RandomForestClassifier(
        n_estimators=260,
        max_depth=8,
        min_samples_leaf=8,
        class_weight="balanced_subsample",
        random_state=5557,
        n_jobs=-1,
    )

    logistic_model.fit(x_train, y_train)
    forest_model.fit(x_train, y_train)

    logistic_prob = logistic_model.predict_proba(x_test)[:, 1]
    forest_prob = forest_model.predict_proba(x_test)[:, 1]
    logistic_pred = (logistic_prob >= 0.5).astype(int)
    forest_pred = (forest_prob >= 0.5).astype(int)

    metrics = {
        "dataset": {
            "rows": int(len(frame)),
            "features": len(FEATURE_COLUMNS),
            "target_default_rate": round(float(y.mean()), 3),
            "test_size": int(len(x_test)),
            "data_type": "synthetic prototype data",
        },
        "logistic_regression": _metrics(y_test, logistic_pred, logistic_prob),
        "random_forest": _metrics(y_test, forest_pred, forest_prob),
    }

    joblib.dump(logistic_model, MODEL_DIR / "logistic_model.joblib")
    joblib.dump(forest_model, MODEL_DIR / "random_forest_model.joblib")
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (MODEL_DIR / "feature_stats.json").write_text(
        json.dumps(_feature_stats(frame, logistic_model, forest_model), indent=2),
        encoding="utf-8",
    )

    _plot_model_comparison(metrics)
    _plot_architecture()

    print("Training complete")
    print(f"Data: {data_path}")
    print(f"Models: {MODEL_DIR}")
    print(f"Assets: {ASSET_DIR}")


if __name__ == "__main__":
    main()
