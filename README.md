# Fraud Detection Prediction App

A simple Streamlit web UI to predict potential fraud given transaction details. It loads a pre-trained pipeline from `fraud_detection/fraud_Detection_pipeline.pkl` and exposes an interactive form.

## Project layout

```
fraud_detection/
  AIML Dataset.csv
  data_analysis_Fraud_Detection.ipynb
  fraud_Detection_pipeline.pkl
  fraud_detection.py
requirements.txt
start.ps1
```

## Quick start (Windows PowerShell)

1) Create and activate the virtual environment, install deps, and start the UI automatically using the provided script:

```powershell
# From the repo root
./start.ps1
```

- Use `-Port 8502` to change the port.
- Use `-NoBrowser` to run headless.
- Use `-Clean` to recreate the `.venv` and reinstall packages.
- Use `-WithModel` to install optional ML dependencies from `requirements-model.txt`.
- Use `-WithDev` to install dev/testing deps from `requirements-dev.txt` and auto-install Playwright browsers.

This will start Streamlit and open `http://localhost:8501` by default.

## Manual start (if you prefer)

```powershell
# From the repo root
py -3 -m venv .venv
. .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt -r requirements-model.txt
streamlit run fraud_detection/fraud_detection.py
```

## End-to-end UI test (optional)

We ship a minimal Playwright-based test that launches the app, fills the form, and checks the prediction section renders. To use it:

```powershell
. .venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-dev.txt
python -m playwright install chromium
pytest -q
```

If browsers are not installed, the test will auto-skip with a helpful message.

## Notes

- Ensure the model file exists at `fraud_detection/fraud_Detection_pipeline.pkl`. If missing, the UI will load but predictions will fail.
- Adjust UI text or thresholds inside `fraud_detection/fraud_detection.py` as needed.
- Dataset and notebook are included for reference; they are not required at runtime.
