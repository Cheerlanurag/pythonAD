# Starts the Sentiment Analyzer
$ErrorActionPreference = "Stop"
streamlit run "sentiment_analyzer/app.py" --server.port 8505 --server.address localhost
