# Anomaly Detection Dashboard

Detect outliers in numeric CSV data using Isolation Forest.

## Run
```powershell
pip install -r anomaly_detection_dashboard/requirements.txt
streamlit run anomaly_detection_dashboard/app.py --server.port 8506
```

## CSV format
- Numeric columns for features; optional `date` column for time plots.
