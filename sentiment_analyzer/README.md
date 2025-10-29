# Sentiment Analyzer

Train a TF‑IDF + Logistic Regression sentiment classifier on a CSV or test free‑form text.

## Run
```powershell
pip install -r sentiment_analyzer/requirements.txt
streamlit run sentiment_analyzer/app.py --server.port 8505
```

## CSV format
- Columns: text,label (binary).
