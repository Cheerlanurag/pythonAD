# Sales Prediction Dashboard

Monthly sales forecasting with Streamlit, pandas, and scikit-learn.

## Features
- Upload CSV, pick date and sales columns
- Auto monthly aggregation (sum/mean)
- Seasonal linear model (trend + month dummies)
- Forecast next month and show metrics + charts
- Sample CSV included

## Setup
```powershell
# Optional venv
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r sales_prediction_dashboard/requirements.txt
```

## Run
```powershell
streamlit run sales_prediction_dashboard/app.py --server.port 8502
```
Then open http://localhost:8502

## CSV format
- Must include a date column (parseable to dates) and a numeric sales column.
- The app resamples to monthly (month start).

## Notes
- Model: LinearRegression with time trend + month dummies; quick and interpretable.
- Improvement ideas: holiday flags, promotions, moving averages, better backtesting.
