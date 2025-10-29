import io
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="wide")

st.title("📉 Customer Churn Predictor")
st.caption("Upload a CSV, select target and features, train a quick model, and predict.")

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
    sample_path = "churn_predictor/sample_churn.csv"
    try:
        df = pd.read_csv(sample_path)
    except Exception:
        df = pd.DataFrame()
else:
    uploaded = st.file_uploader("Upload CSV", type=["csv"]) 
    df = load_csv(uploaded)

if df.empty:
    st.info("Provide a CSV. Include a binary target column like 'churn' (0/1 or No/Yes).")
    st.stop()

st.subheader("Preview")
st.dataframe(df.head(20), use_container_width=True)

cols = list(df.columns)
with st.expander("Select columns", expanded=True):
    target_col = st.selectbox("Target column (binary)", cols)
    feature_cols = st.multiselect("Feature columns", [c for c in cols if c != target_col], default=[c for c in cols if c != target_col])

if not feature_cols:
    st.error("Select at least one feature column.")
    st.stop()

# Prepare target
y_raw = df[target_col].astype(str)
# Map common labels to 0/1
mapping = {"no": 0, "yes": 1, "false": 0, "true": 1, "0": 0, "1": 1}
y = y_raw.str.strip().str.lower().map(mapping)
# If mapping failed for many, try factorize and warn
if y.isna().mean() > 0.2:
    y, uniques = pd.factorize(y_raw)
    st.warning(f"Target wasn't clearly binary. Factorized into {len(uniques)} classes; treating class 1 as positive.")
X = df[feature_cols].copy()

# Split and type-detect
num_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(X[c])]
cat_cols = [c for c in feature_cols if c not in num_cols]

with st.sidebar:
    st.header("Training")
    test_size = st.slider("Test size", 0.1, 0.4, 0.2, step=0.05)
    C = st.slider("LogReg C (inverse regularization)", 0.01, 10.0, 1.0)
    max_iter = st.slider("Max iterations", 100, 2000, 500, step=50)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42, stratify=None)

pre = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(with_mean=False), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ],
    remainder="drop",
)

clf = Pipeline([
    ("pre", pre),
    ("model", LogisticRegression(C=C, max_iter=int(max_iter), n_jobs=None, solver="lbfgs")),
])

with st.spinner("Training model..."):
    clf.fit(X_train, y_train)

# Evaluate
proba = None
try:
    proba = clf.predict_proba(X_test)[:, 1]
except Exception:
    pass
pred = clf.predict(X_test)
acc = accuracy_score(y_test, pred)
auc = roc_auc_score(y_test, proba) if proba is not None and len(np.unique(y_test)) == 2 else None

st.subheader("Metrics")
col1, col2 = st.columns(2)
with col1:
    st.metric("Accuracy", f"{acc:.3f}")
with col2:
    st.metric("ROC AUC", f"{auc:.3f}" if auc is not None else "n/a")

st.subheader("Confusion matrix")
st.write(pd.DataFrame(confusion_matrix(y_test, pred)))

st.subheader("Classification report")
st.text(classification_report(y_test, pred))

st.subheader("Predict on full data")
try:
    df_out = df.copy()
    df_out["churn_proba"] = clf.predict_proba(df[feature_cols])[:, 1]
    st.dataframe(df_out.head(20), use_container_width=True)
    st.download_button("Download predictions CSV", data=df_out.to_csv(index=False), file_name="churn_predictions.csv", mime="text/csv")
except Exception:
    st.info("Model doesn't support probabilities; predictions only.")
