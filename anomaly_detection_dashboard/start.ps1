# Starts the Anomaly Detection Dashboard
$ErrorActionPreference = "Stop"
streamlit run "anomaly_detection_dashboard/app.py" --server.port 8506 --server.address localhost
