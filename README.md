[README_short.md](https://github.com/user-attachments/files/30283469/README_short.md)
# Loan Default Risk Predictor

A machine learning app that predicts the probability a loan applicant will default, based on financial and demographic features.

**🔗 Live demo:** [loan-default-demo.streamlit.app](https://loan-default-demo-r48qsegkiwfqrvqzrswyrf.streamlit.app)

## Overview

Trained and compared three classification models on a dataset of 255K+ loan records:

| Model | Accuracy | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.68 | 0.70 | 0.33 | 0.75 |
| Random Forest | 0.89 | 0.06 | 0.10 | 0.75 |
| **XGBoost (deployed)** | 0.71 | 0.67 | 0.35 | 0.76 |

XGBoost was selected for deployment — it catches far more actual defaults (recall) than Random Forest, which matters most for a risk model.

## Tech stack

- **scikit-learn** — preprocessing pipeline (imputation, scaling, one-hot encoding)
- **XGBoost** — classification model
- **Streamlit** — interactive web app / deployment

## Files

- `Loan_Default_Prediction.ipynb` — full analysis, training, and evaluation
- `app.py` — Streamlit app
- `model.pkl` — trained pipeline (preprocessing + model)
- `requirements.txt` — dependencies

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Disclaimer

Educational demo only — not intended for real lending decisions.
