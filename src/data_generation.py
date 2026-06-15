"""Synthetic credit-risk data generation for CreditLens AI."""

from __future__ import annotations

import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "age",
    "annual_income",
    "debt_to_income",
    "credit_utilisation",
    "delinquencies_12m",
    "employment_years",
    "loan_amount",
    "loan_term_months",
    "savings_balance",
    "existing_loans",
]

FEATURE_LABELS = {
    "age": "Age",
    "annual_income": "Annual income",
    "debt_to_income": "Debt-to-income ratio",
    "credit_utilisation": "Credit utilisation",
    "delinquencies_12m": "Delinquencies in last 12 months",
    "employment_years": "Employment years",
    "loan_amount": "Loan amount",
    "loan_term_months": "Loan term",
    "savings_balance": "Savings balance",
    "existing_loans": "Existing loans",
}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_synthetic_credit_data(
    n_samples: int = 3000, random_state: int = 5557
) -> pd.DataFrame:
    """Generate a reproducible, finance-shaped synthetic credit dataset.

    The target is intentionally synthetic. It creates a realistic prototype
    dataset without implying that the model is valid for real lending.
    """

    rng = np.random.default_rng(random_state)

    age = np.clip(rng.normal(38, 11, n_samples), 21, 75).round()
    annual_income = np.clip(
        rng.lognormal(mean=np.log(76000), sigma=0.45, size=n_samples), 24000, 240000
    )
    debt_to_income = np.clip(rng.beta(2.2, 5.0, n_samples) * 0.95, 0.02, 0.9)
    credit_utilisation = np.clip(rng.beta(2.0, 3.2, n_samples), 0.01, 0.99)
    delinquencies_12m = np.clip(
        rng.poisson(0.35 + 1.1 * (credit_utilisation > 0.72), n_samples), 0, 7
    )
    employment_years = np.clip((age - 21) * rng.beta(2.0, 3.0, n_samples), 0, 40)
    loan_amount = np.clip(
        rng.normal(26000, 12500, n_samples)
        + 0.11 * annual_income
        + 18000 * credit_utilisation,
        2000,
        140000,
    )
    loan_term_months = rng.choice(
        [12, 24, 36, 48, 60, 72], size=n_samples, p=[0.08, 0.17, 0.32, 0.21, 0.16, 0.06]
    )
    savings_balance = np.clip(
        rng.gamma(2.4, 5200, n_samples) + 0.06 * annual_income - 9500 * debt_to_income,
        0,
        110000,
    )
    existing_loans = np.clip(
        rng.poisson(1.0 + 2.8 * debt_to_income + 0.8 * (loan_amount > 60000), n_samples),
        0,
        8,
    )

    young_or_late_career = ((age < 25) | (age > 62)).astype(float)
    raw_logit = (
        -2.15
        - 0.000012 * annual_income
        + 3.15 * debt_to_income
        + 2.55 * credit_utilisation
        + 0.58 * delinquencies_12m
        - 0.055 * employment_years
        + 0.000018 * loan_amount
        + 0.0065 * (loan_term_months - 36)
        - 0.000035 * savings_balance
        + 0.17 * existing_loans
        + 0.28 * young_or_late_career
    )
    logit = 1.8 * raw_logit + rng.normal(0, 0.20, n_samples)

    default_probability = np.clip(_sigmoid(logit), 0.02, 0.96)
    default_risk = rng.binomial(1, default_probability)

    return pd.DataFrame(
        {
            "age": age.astype(int),
            "annual_income": annual_income.round(2),
            "debt_to_income": debt_to_income.round(3),
            "credit_utilisation": credit_utilisation.round(3),
            "delinquencies_12m": delinquencies_12m.astype(int),
            "employment_years": employment_years.round(1),
            "loan_amount": loan_amount.round(2),
            "loan_term_months": loan_term_months.astype(int),
            "savings_balance": savings_balance.round(2),
            "existing_loans": existing_loans.astype(int),
            "default_risk": default_risk.astype(int),
        }
    )


if __name__ == "__main__":
    frame = generate_synthetic_credit_data()
    frame.to_csv("data/credit_data_synthetic.csv", index=False)
    print(f"Generated {len(frame):,} rows at data/credit_data_synthetic.csv")
