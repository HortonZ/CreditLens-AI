"""Prediction utilities for the Streamlit application."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from data_generation import FEATURE_COLUMNS, FEATURE_LABELS


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"


@lru_cache(maxsize=1)
def load_artifacts() -> dict:
    required = [
        MODEL_DIR / "logistic_model.joblib",
        MODEL_DIR / "random_forest_model.joblib",
        MODEL_DIR / "metrics.json",
        MODEL_DIR / "feature_stats.json",
    ]
    missing = [str(path.relative_to(ROOT)) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing model artifacts: "
            + ", ".join(missing)
            + ". Run `python src/train_models.py` first."
        )

    return {
        "logistic": joblib.load(MODEL_DIR / "logistic_model.joblib"),
        "forest": joblib.load(MODEL_DIR / "random_forest_model.joblib"),
        "metrics": json.loads((MODEL_DIR / "metrics.json").read_text(encoding="utf-8")),
        "feature_stats": json.loads((MODEL_DIR / "feature_stats.json").read_text(encoding="utf-8")),
    }


def borrower_frame(values: dict) -> pd.DataFrame:
    return pd.DataFrame([{feature: values[feature] for feature in FEATURE_COLUMNS}])


def validate_inputs(values: dict) -> list[str]:
    errors: list[str] = []
    if values["loan_amount"] <= 0:
        errors.append("Loan amount must be greater than zero.")
    if values["annual_income"] <= 0:
        errors.append("Annual income must be greater than zero.")
    if not 0 <= values["debt_to_income"] <= 0.95:
        errors.append("Debt-to-income ratio must be between 0 and 0.95.")
    if not 0 <= values["credit_utilisation"] <= 1:
        errors.append("Credit utilisation must be between 0 and 1.")
    if values["loan_amount"] > values["annual_income"] * 2.5:
        errors.append("Loan amount is unusually high relative to income; send to manual review.")
    return errors


def _risk_level(probability: float) -> tuple[str, str]:
    if probability < 0.35:
        return "Low", "Standard review"
    if probability < 0.65:
        return "Moderate", "Analyst review recommended"
    return "High", "Enhanced manual review required"


def _factor_explanations(values: dict, feature_stats: dict, limit: int = 5) -> list[dict]:
    factors = []
    for feature in FEATURE_COLUMNS:
        stats = feature_stats[feature]
        std = stats["std"] or 1.0
        z_score = (float(values[feature]) - stats["mean"]) / std
        signal_weight = abs(stats["logistic_coefficient"]) + stats["random_forest_importance"]
        contribution = abs(z_score) * signal_weight
        increases_risk = (z_score * stats["logistic_coefficient"]) > 0

        if abs(z_score) < 0.18:
            direction = "close to the training average"
        elif increases_risk:
            direction = "pushing risk upward"
        else:
            direction = "pushing risk downward"

        factors.append(
            {
                "feature": feature,
                "label": FEATURE_LABELS[feature],
                "value": values[feature],
                "direction": direction,
                "score": contribution,
                "typical_range": f"{stats['p10']:.2f} to {stats['p90']:.2f}",
            }
        )

    return sorted(factors, key=lambda item: item["score"], reverse=True)[:limit]


def predict_risk(values: dict) -> dict:
    artifacts = load_artifacts()
    frame = borrower_frame(values)

    logistic_probability = float(artifacts["logistic"].predict_proba(frame)[:, 1][0])
    forest_probability = float(artifacts["forest"].predict_proba(frame)[:, 1][0])
    average_probability = (logistic_probability + forest_probability) / 2
    level, decision = _risk_level(average_probability)

    return {
        "logistic_probability": logistic_probability,
        "forest_probability": forest_probability,
        "average_probability": average_probability,
        "risk_level": level,
        "decision": decision,
        "model_disagreement": abs(logistic_probability - forest_probability),
        "top_factors": _factor_explanations(values, artifacts["feature_stats"]),
        "metrics": artifacts["metrics"],
    }
