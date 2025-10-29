import io
from datetime import datetime
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="Sales Prediction Dashboard", page_icon="📈", layout="wide")

st.title("📈 Sales Prediction Dashboard")
st.caption("Upload sales data, we’ll aggregate monthly and forecast next month.")

@st.cache_data(show_spinner=False)
def load_csv(file) -> pd.DataFrame:
    try:
        if isinstance(file, (str, bytes)):
            return pd.read_csv(io.BytesIO(file) if isinstance(file, bytes) else file)
        return pd.read_csv(file)
    except Exception as e:
        st.error(f"Failed to read CSV: {e}")
        return pd.DataFrame()


def prepare_monthly(df: pd.DataFrame, date_col: str, value_col: str, agg: str = "sum") -> pd.Series:
    s = df.copy()
    s[date_col] = pd.to_datetime(s[date_col], errors="coerce")
    s = s.dropna(subset=[date_col])
    s = s.sort_values(date_col)
    s[value_col] = pd.to_numeric(s[value_col], errors="coerce")
    s = s.dropna(subset=[value_col])
    s = s.set_index(date_col)[value_col]
    rule = "MS"  # Month start
    if agg == "sum":
        m = s.resample(rule).sum().astype(float)
    else:
        m = s.resample(rule).mean().astype(float)
    m = m[m.notna()]
    return m


def build_features(monthly: pd.Series) -> Tuple[pd.DataFrame, np.ndarray]:
    df = monthly.to_frame(name="y").copy()
    df["t"] = np.arange(1, len(df) + 1, dtype=int)
    # Ensure a typed DatetimeIndex for month extraction
    dt_index = pd.DatetimeIndex(df.index)
    # Extract month via Series.dt for clearer typing
    df["month"] = pd.Series(dt_index, dtype="datetime64[ns]").dt.month.to_numpy(dtype=int)
    month_dummies = pd.get_dummies(df["month"].astype(int), prefix="m", drop_first=True)
    X = pd.concat([df[["t"]], month_dummies], axis=1)
    y = df["y"].to_numpy(dtype=float)
    return X, y


def predict_next_month(monthly: pd.Series) -> tuple[Optional[float], dict]:
    if len(monthly) < 6:
        return None, {"error": "Not enough data. Provide at least 6 months."}
    X, y = build_features(monthly)
    model = LinearRegression()
    model.fit(X, y)

    # Next month index and features
    # Work with an explicit DatetimeIndex for safety
    idx = pd.DatetimeIndex(monthly.index)
    last_date = pd.Timestamp(idx[-1])
    # Compute next month start via Period arithmetic to avoid operator issues
    next_date = (last_date.to_period("M") + 1).to_timestamp(how="start")
    next_t = X.shape[0] + 1
    next_month = next_date.month
    # Rebuild dummies columns for next row to match training columns
    month_cols = [c for c in X.columns if c.startswith("m_")]
    next_row = {"t": next_t}
    for c in month_cols:
        mon = int(c.split("_")[1])
        next_row[c] = 1 if mon == next_month else 0
    x_next = pd.DataFrame([next_row], columns=X.columns)
    yhat = float(model.predict(x_next)[0])

    # In-sample fit quality (rough)
    y_fit = model.predict(X)
    mae = float(np.mean(np.abs(y - y_fit)))
    mape = float(np.mean(np.abs((y - y_fit) / np.maximum(np.abs(y), 1e-6))) * 100.0)

    return yhat, {
        "last_date": last_date,
        "next_date": next_date,
        "mae": mae,
        "mape": mape,
    }


with st.sidebar:
    st.header("Settings")
    use_sample = st.checkbox("Use sample data", value=True)
    agg = st.selectbox("Monthly aggregation", ["sum", "mean"], index=0)
    show_fit = st.checkbox("Show fitted line", value=False)

if use_sample:
    sample_path = "sales_prediction_dashboard/sample_sales.csv"
    try:
        df = pd.read_csv(sample_path)
    except Exception:
        df = pd.DataFrame()
else:
    uploaded = st.file_uploader("Upload CSV", type=["csv"]) 
    df = load_csv(uploaded) if uploaded is not None else pd.DataFrame()

if df.empty:
    st.info("Provide a CSV with at least a date column and a numeric sales column.")
    st.stop()

# Column selectors
cols = list(df.columns)
with st.expander("Select columns", expanded=True):
    date_col = st.selectbox("Date column", cols)
    value_col = st.selectbox("Sales column", cols, index=min(1, len(cols)-1))

monthly = prepare_monthly(df, date_col, value_col, agg=agg)
if monthly.empty:
    st.error("No valid data after parsing. Check selected columns.")
    st.stop()

pred, meta = predict_next_month(monthly)
if pred is None:
    st.error(meta.get("error", "Prediction failed."))
    st.stop()

st.subheader("Monthly sales")
st.line_chart(monthly, height=300)

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Last month", f"{monthly.iloc[-1]:,.0f}")
with col2:
    st.metric("Predicted next month", f"{pred:,.0f}")
with col3:
    st.metric("MAPE (in-sample)", f"{meta['mape']:.1f}%")

# Append forecast for display/download
hist = monthly.copy()
fcst = pd.Series([pred], index=[meta["next_date"]], name="forecast")
combo = pd.concat([hist.rename("actual"), fcst])

st.subheader("Forecast chart")
st.line_chart(combo, height=320)

# Download
out_df = pd.DataFrame({"date": combo.index, "value": combo.values, "type": ["actual"]*len(hist) + ["forecast"]})
out_df["date"] = out_df["date"].dt.strftime("%Y-%m-%d")
st.download_button("Download monthly + forecast CSV", data=out_df.to_csv(index=False), file_name="monthly_forecast.csv", mime="text/csv")

st.caption("Simple seasonal linear model (trend + month dummies). For production, consider adding holidays, promos, and better validation.")
