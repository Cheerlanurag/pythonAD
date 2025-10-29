import io
from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import IsolationForest

st.set_page_config(page_title="Anomaly Detection Dashboard", page_icon="🚨", layout="wide")

st.title("🚨 Anomaly Detection Dashboard")
st.caption("Upload numeric CSV, detect outliers with Isolation Forest, and visualize.")

@st.cache_data(show_spinner=False)
def load_csv(file) -> pd.DataFrame:
    try:
        if file is None:
            return pd.DataFrame()
        if isinstance(file, (str, bytes)):
            return pd.read_csv(io.BytesIO(file) if isinstance(file, bytes) else file)
        return pd.read_csv(file)
    except Exception as e:
        st.error(f"Failed to read CSV: {e}")
        return pd.DataFrame()

with st.sidebar:
    st.header("Data")
    use_sample = st.checkbox("Use sample data", value=True)

if use_sample:
    sample_path = "anomaly_detection_dashboard/sample_data.csv"
    try:
        df = pd.read_csv(sample_path)
    except Exception:
        df = pd.DataFrame()
else:
    uploaded = st.file_uploader("Upload CSV", type=["csv"]) 
    df = load_csv(uploaded)

if df.empty:
    st.info("Provide a CSV with numeric columns; optional 'date' column for plotting.")
    st.stop()

# Column selection
cols = list(df.columns)
with st.expander("Select columns", expanded=True):
    time_col = st.selectbox("Time column (optional)", ["(none)"] + cols, index=0)
    # Default to numeric-looking columns only
    numeric_defaults = [
        c for c in cols
        if c != time_col and pd.to_numeric(df[c], errors="coerce").notna().sum() > 0
    ]
    feature_cols = st.multiselect("Feature columns (numeric)", cols, default=numeric_defaults)

if not feature_cols:
    st.error("Select at least one feature column.")
    st.stop()

X = df[feature_cols].apply(pd.to_numeric, errors="coerce")
X = X.dropna()
if X.empty:
    st.error("No valid numeric rows after cleaning. Check selected columns.")
    st.stop()

with st.sidebar:
    st.header("Model")
    contamination = st.slider("Contamination (expected outlier fraction)", 0.01, 0.2, 0.05, step=0.01)
    n_estimators = st.slider("Trees", 50, 400, 200, step=50)
    random_state = 42

with st.spinner("Fitting Isolation Forest..."):
    iso = IsolationForest(n_estimators=int(n_estimators), contamination=float(contamination), random_state=random_state)
    iso.fit(X)

scores = -iso.decision_function(X)  # higher -> more anomalous
preds = iso.predict(X)  # -1 outlier, 1 inlier

out = X.copy()
out["anomaly_score"] = scores
out["is_outlier"] = (preds == -1).astype(int)

st.subheader("Results")
st.dataframe(out.head(20), use_container_width=True)
st.download_button("Download scores CSV", data=out.to_csv(), file_name="anomaly_scores.csv")

# Plot
if time_col != "(none)" and time_col in df.columns:
    ts = pd.DataFrame({
        "time": df.loc[X.index, time_col],
        "score": scores,
        "is_outlier": (preds == -1).astype(int),
    }).dropna()
    st.subheader("Anomaly score over time")
    st.line_chart(ts.set_index("time")["score"], height=300)
    st.caption("Points with highest scores are more anomalous.")
