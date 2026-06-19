# PulseSure AI

Production-ready Streamlit dashboard for smoker-status classification and medical insurance analytics using the supplied tuned Gradient Boosting model.

## Features

- Six-page SaaS-style interface: Home, Prediction, Analytics, Data Insights, Model Performance, and About.
- Feature-aligned inference using the exact one-hot encoding pattern from the training notebook.
- Confidence score, probability gauge, recommendations, and downloadable prediction reports.
- Interactive Plotly portfolio analytics, quality checks, ROC curve, confusion matrix, and feature importance.
- Responsive glassmorphism UI with runtime dark/light themes.
- Cached data/model loading and safe startup/inference error handling.

## Project structure

```text
smoker-risk-intelligence/
├── app.py
├── core/
│   ├── __init__.py
│   ├── data.py
│   ├── model.py
│   └── ui.py
├── .streamlit/config.toml
├── Dockerfile
├── expenses.csv
├── gradient_boosting_model.pkl
├── Gradient_Boosting.ipynb
├── requirements.txt
└── README.md
```

## Local setup

Python 3.11 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501`.

## Docker deployment

```bash
docker build -t pulsesure-ai .
docker run --rm -p 8501:8501 pulsesure-ai
```

## Streamlit Community Cloud

Push this folder to a Git repository, choose `app.py` as the entry point, and deploy. The model and dataset must remain beside `app.py`.

## Model contract

- Target: `smoker` (`yes` = 1, `no` = 0)
- Inputs: `age`, `sex`, `bmi`, `children`, `region`, `charges`
- Algorithm: `GradientBoostingClassifier`
- Serialized scikit-learn version: `1.6.1`
- Evaluation split: 20%, `random_state=42`

## Responsible use

This application is a demonstration and decision-support product. It does not establish smoking status, provide medical advice, or authorize autonomous insurance decisions. Validate lawful purpose, fairness, calibration, security, and human-review controls before production use.
