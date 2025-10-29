# Customer Churn Predictor

Train a quick classification model on your CSV to estimate churn probability.

## Run
```powershell
pip install -r churn_predictor/requirements.txt
streamlit run churn_predictor/app.py --server.port 8504
```

## CSV format
- One binary target column (e.g., churn) and feature columns (numeric/categorical).
- The app detects column types, one-hot encodes categoricals, and scales numerics.
