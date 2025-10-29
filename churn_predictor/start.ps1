# Starts the Churn Predictor
$ErrorActionPreference = "Stop"
streamlit run "churn_predictor/app.py" --server.port 8504 --server.address localhost
