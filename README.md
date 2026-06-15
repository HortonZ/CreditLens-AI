# CreditLens AI

CreditLens AI is an explainable loan default risk screening prototype for the FINS5557 Applied AI in Finance Track A project. It uses two trained machine-learning models to estimate applicant default risk and explain the strongest local risk signals.

## Features

- Streamlit web application for local demonstration
- Logistic regression and random forest default-risk classifiers
- Synthetic credit-risk dataset generation
- Risk level classification: Low, Moderate, High
- Model disagreement indicator for human-review triggers
- Local explanation table showing major risk drivers
- Model evaluation dashboard with accuracy, precision, recall, F1, and ROC-AUC
- Ethics and limitations page for responsible-AI discussion
- No hardcoded API keys or external model calls

## Project Structure

```text
CreditLens_AI_Project
├── app.py
├── README.md
├── START_HERE_CN.md
├── requirements.txt
├── run_app_windows.bat
├── data/
├── models/
├── assets/
├── src/
│   ├── data_generation.py
│   ├── train_models.py
│   └── model_utils.py
└── docs/
```

## Local Setup

On Windows, double-click:

```text
run_app_windows.bat
```

Manual setup:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src\train_models.py
streamlit run app.py
```

Then open:

```text
http://localhost:8501
```

If `python` is not on PATH on this machine, use the bundled runtime directly:

```powershell
& "C:\Users\18145\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe src\train_models.py
.venv\Scripts\python.exe -m streamlit run app.py
```

## Usage Example

1. Open the Risk Screener page.
2. Enter applicant details such as income, debt-to-income ratio, loan amount, and delinquencies.
3. Click `Run risk screen`.
4. Review default probability, risk level, model disagreement, and top risk drivers.

## Model Notes

The current dataset is synthetic and is designed only for a working prototype. The application must not be used for real credit decisions. A production system would require representative data, fairness testing, model monitoring, privacy controls, and formal governance review.

## Environment Variables

This prototype does not require API keys. If future versions add an external API, store secrets in `.env` or `.streamlit/secrets.toml` and never commit them to GitHub.

## Known Issues

- Synthetic data limits real-world validity.
- Explanation signals are simplified and intended for demonstration.
- The model has not been calibrated on real loan outcomes.

## Planned Enhancements

- Add SHAP-based explanations.
- Calibrate probabilities on a real, permissioned credit dataset.
- Add exportable PDF screening reports.
- Add authentication and audit logging for production-style governance.
