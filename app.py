from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "src"))

from data_generation import FEATURE_COLUMNS, FEATURE_LABELS  # noqa: E402
from model_utils import load_artifacts, predict_risk, validate_inputs  # noqa: E402


st.set_page_config(
    page_title="CreditLens AI",
    page_icon="CL",
    layout="wide",
    initial_sidebar_state="expanded",
)


STYLE = """
<style>
    .main .block-container { padding-top: 2rem; max-width: 1180px; }
    .metric-card {
        border: 1px solid #dbe3ef;
        border-radius: 8px;
        padding: 1rem 1.1rem;
        background: #ffffff;
        min-height: 112px;
    }
    .metric-label { color: #64748b; font-size: .85rem; margin-bottom: .35rem; }
    .metric-value { color: #0f172a; font-size: 1.65rem; font-weight: 750; }
    .risk-low { color: #166534; }
    .risk-moderate { color: #92400e; }
    .risk-high { color: #991b1b; }
    .subtle { color: #64748b; }
    div[data-testid="stSidebar"] { border-right: 1px solid #e2e8f0; }
</style>
"""
st.markdown(STYLE, unsafe_allow_html=True)


def probability_card(label: str, probability: float, accent_class: str = "") -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value {accent_class}">{probability:.1%}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def default_inputs() -> dict:
    return {
        "age": 34,
        "annual_income": 78000.0,
        "debt_to_income": 0.32,
        "credit_utilisation": 0.46,
        "delinquencies_12m": 0,
        "employment_years": 6.0,
        "loan_amount": 32000.0,
        "loan_term_months": 36,
        "savings_balance": 14500.0,
        "existing_loans": 2,
    }


def collect_inputs() -> dict:
    with st.sidebar.form("borrower_form"):
        st.subheader("Applicant profile")
        values = {}
        values["age"] = st.slider(FEATURE_LABELS["age"], 21, 75, 34)
        values["annual_income"] = st.number_input(
            FEATURE_LABELS["annual_income"], min_value=10000.0, max_value=300000.0, value=78000.0, step=1000.0
        )
        values["debt_to_income"] = st.slider(FEATURE_LABELS["debt_to_income"], 0.0, 0.95, 0.32, 0.01)
        values["credit_utilisation"] = st.slider(FEATURE_LABELS["credit_utilisation"], 0.0, 1.0, 0.46, 0.01)
        values["delinquencies_12m"] = st.slider(FEATURE_LABELS["delinquencies_12m"], 0, 7, 0)
        values["employment_years"] = st.slider(FEATURE_LABELS["employment_years"], 0.0, 40.0, 6.0, 0.5)
        values["loan_amount"] = st.number_input(
            FEATURE_LABELS["loan_amount"], min_value=1000.0, max_value=180000.0, value=32000.0, step=1000.0
        )
        values["loan_term_months"] = st.selectbox(
            FEATURE_LABELS["loan_term_months"], [12, 24, 36, 48, 60, 72], index=2
        )
        values["savings_balance"] = st.number_input(
            FEATURE_LABELS["savings_balance"], min_value=0.0, max_value=150000.0, value=14500.0, step=500.0
        )
        values["existing_loans"] = st.slider(FEATURE_LABELS["existing_loans"], 0, 8, 2)
        submitted = st.form_submit_button("Run risk screen", use_container_width=True)

    if "last_values" not in st.session_state:
        st.session_state["last_values"] = default_inputs()
    if submitted:
        st.session_state["last_values"] = values
    return st.session_state["last_values"]


def render_risk_screener() -> None:
    values = collect_inputs()
    st.title("CreditLens AI")
    st.caption("Explainable loan default risk screening prototype for FINS5557 Track A.")

    errors = validate_inputs(values)
    if errors:
        for error in errors:
            st.warning(error)

    try:
        result = predict_risk(values)
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.code("python src/train_models.py", language="bash")
        return

    risk_class = {
        "Low": "risk-low",
        "Moderate": "risk-moderate",
        "High": "risk-high",
    }[result["risk_level"]]

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        probability_card("Average default probability", result["average_probability"], risk_class)
    with col2:
        probability_card("Logistic regression", result["logistic_probability"])
    with col3:
        probability_card("Random forest", result["forest_probability"])
    with col4:
        probability_card("Model disagreement", result["model_disagreement"])

    st.markdown(
        f"### Risk level: <span class='{risk_class}'>{result['risk_level']}</span>",
        unsafe_allow_html=True,
    )
    st.write(result["decision"])

    left, right = st.columns([1.1, 0.9], gap="large")
    with left:
        st.subheader("Top risk drivers")
        factor_rows = [
            {
                "Factor": item["label"],
                "Applicant value": item["value"],
                "Typical synthetic range": item["typical_range"],
                "Signal": item["direction"],
            }
            for item in result["top_factors"]
        ]
        st.dataframe(pd.DataFrame(factor_rows), hide_index=True, use_container_width=True)

    with right:
        st.subheader("Model probabilities")
        chart_data = pd.DataFrame(
            {
                "Model": ["Logistic regression", "Random forest", "Average"],
                "Default probability": [
                    result["logistic_probability"],
                    result["forest_probability"],
                    result["average_probability"],
                ],
            }
        )
        st.bar_chart(chart_data, x="Model", y="Default probability", color="#2563eb", use_container_width=True)

    with st.expander("Current input vector"):
        st.dataframe(pd.DataFrame([{FEATURE_LABELS[key]: values[key] for key in FEATURE_COLUMNS}]), use_container_width=True)


def render_evaluation() -> None:
    st.title("Model Evaluation")
    artifacts = load_artifacts()
    metrics = artifacts["metrics"]

    st.write(
        "The current prototype is trained on synthetic credit-risk data. Metrics demonstrate that the pipeline runs end to end; they are not evidence of production readiness."
    )

    dataset = metrics["dataset"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{dataset['rows']:,}")
    c2.metric("Features", dataset["features"])
    c3.metric("Default rate", f"{dataset['target_default_rate']:.1%}")
    c4.metric("Test cases", f"{dataset['test_size']:,}")

    comparison = pd.DataFrame(
        [
            {"Model": "Logistic Regression", **{k: v for k, v in metrics["logistic_regression"].items() if k != "confusion_matrix"}},
            {"Model": "Random Forest", **{k: v for k, v in metrics["random_forest"].items() if k != "confusion_matrix"}},
        ]
    )
    st.dataframe(comparison, hide_index=True, use_container_width=True)

    image_path = ROOT / "assets" / "model_comparison.png"
    if image_path.exists():
        st.image(str(image_path), caption="Held-out test set comparison")

    data_path = ROOT / "data" / "credit_data_synthetic.csv"
    if data_path.exists():
        with st.expander("Preview synthetic dataset"):
            st.dataframe(pd.read_csv(data_path).head(20), hide_index=True, use_container_width=True)


def render_ethics() -> None:
    st.title("Ethics and Limitations")
    st.markdown(
        """
        - Synthetic data means the model must not be used for real lending decisions.
        - Credit-risk systems can amplify historical bias if trained on unrepresentative or proxy-sensitive data.
        - Human review is required for high-risk or high-disagreement cases.
        - No personal data is stored by this local prototype.
        - A production version would need privacy controls, audit logging, model monitoring, and governance review under relevant obligations such as the Privacy Act 1988 and APRA CPS 234.
        """
    )


def render_about() -> None:
    st.title("About the Prototype")
    st.write(
        "CreditLens AI screens a loan applicant profile with two machine-learning classifiers and returns a risk estimate, model disagreement, and local explanation signals."
    )

    architecture = ROOT / "assets" / "architecture.png"
    if architecture.exists():
        st.image(str(architecture), caption="System architecture")

    st.subheader("Assignment fit")
    st.markdown(
        """
        - Finance context: consumer loan default screening.
        - AI/ML component: logistic regression and random forest classifiers.
        - Engineering evidence: modular training, saved artifacts, input validation, and a Streamlit UI.
        - Evaluation: accuracy, precision, recall, F1, ROC-AUC, and test-set confusion matrices.
        - Limitations: clearly labels synthetic data and requires human review.
        """
    )


def main() -> None:
    page = st.sidebar.radio(
        "Navigation",
        ["Risk Screener", "Model Evaluation", "Ethics and Limitations", "About"],
    )

    if page == "Risk Screener":
        render_risk_screener()
    elif page == "Model Evaluation":
        render_evaluation()
    elif page == "Ethics and Limitations":
        render_ethics()
    else:
        render_about()


if __name__ == "__main__":
    main()
