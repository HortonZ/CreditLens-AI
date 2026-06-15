# Deployment Guide

## Local Deployment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src\train_models.py
streamlit run app.py
```

Open `http://localhost:8501`.

## Streamlit Community Cloud

1. Push the repository to GitHub.
2. Go to Streamlit Community Cloud.
3. Create a new app from the GitHub repository.
4. Set the main file path to `app.py`.
5. Deploy.

## Required Files

- `app.py`
- `requirements.txt`
- `src/`
- `models/`
- `data/`
- `assets/`

If model files are not committed, run `python src/train_models.py` before deployment or add a deployment startup step.
