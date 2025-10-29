import io
from typing import Optional, Dict

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

st.set_page_config(page_title="Sentiment Analyzer", page_icon="💬", layout="wide")

st.title("💬 Sentiment Analyzer")
st.caption("Train a quick text sentiment classifier or test individual sentences.")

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

@st.cache_data(show_spinner=True)
def load_csv_from_url(url: str, nrows: Optional[int] = None) -> pd.DataFrame:
    try:
        if not url:
            return pd.DataFrame()
        return pd.read_csv(url, nrows=None if not nrows or int(nrows) <= 0 else int(nrows))
    except Exception as e:
        st.error(f"Failed to fetch CSV from URL: {e}")
        return pd.DataFrame()

def prepare_data(df: pd.DataFrame, text_col: str, label_col: str):
    X = df[text_col].astype(str)
    y_raw = df[label_col].astype(str)
    mapping = {"neg": 0, "negative": 0, "0": 0, "no": 0, "pos": 1, "positive": 1, "1": 1, "yes": 1}
    y = y_raw.str.lower().map(mapping)
    label_names = None
    if y.isna().mean() > 0.2:
        y, uniques = pd.factorize(y_raw)
        label_names = {i: str(name) for i, name in enumerate(uniques)}
        st.warning(f"Labels factorized into {len(uniques)} classes; treating class 1 as positive.")
    else:
        if y.isna().any():
            mask = ~y.isna()
            dropped = int((~mask).sum())
            if dropped > 0:
                st.warning(f"Dropped {dropped} rows with unknown labels after mapping.")
            X, y = X[mask], y[mask]
        y = y.astype(int)
        label_names = {0: "negative", 1: "positive"}
    return X, y, label_names

def dataset_stats(y) -> str:
    ys = pd.Series(y)
    return f"Rows: {len(ys):,}; Classes: {int(ys.nunique())}; Dist: {ys.value_counts().to_dict()}"

def _can_stratify(y, test_size) -> bool:
    yc = pd.Series(y)
    cc = yc.value_counts()
    n_classes, n_samples = int(cc.shape[0]), int(len(yc))
    test_n = int(round(float(test_size) * n_samples)) if test_size < 1 else int(test_size)
    train_n = n_samples - test_n
    return n_classes > 1 and cc.min() >= 2 and test_n >= n_classes and train_n >= n_classes

def stratified_split(X, y, test_size):
    yc = pd.Series(y)
    stratify_target = yc if _can_stratify(yc, test_size) else None
    if stratify_target is None and yc.nunique() > 1:
        st.info("Dataset too small for stratified split; falling back to non-stratified split. Consider increasing test size or data per class.")
    try:
        return train_test_split(X, y, test_size=test_size, random_state=42, stratify=stratify_target)
    except ValueError as e:
        st.warning(f"Stratified split failed: {e}. Using non-stratified split.")
        return train_test_split(X, y, test_size=test_size, random_state=42, stratify=None)

def _custom_stopwords():
    return sorted(list(set(ENGLISH_STOP_WORDS) - {"no", "not", "nor", "never", "n't"}))

def make_pipeline(max_features: int, C: float) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(max_features=int(max_features), ngram_range=(1, 2), stop_words=_custom_stopwords())),
        ("clf", LogisticRegression(max_iter=2000, C=C, solver="saga", class_weight="balanced", n_jobs=None)),
    ])

def evaluate(pipe: Pipeline, X_test, y_test):
    pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, pred)
    cm = confusion_matrix(y_test, pred)
    # zero_division=0 avoids noisy warnings when a class is missing in predictions
    cr = classification_report(y_test, pred, zero_division=0)
    return acc, cm, cr

def try_predict(pipe: Pipeline, text: str, threshold: float, label_names: Optional[Dict[int, str]]):
    try:
        vec = pipe.named_steps["tfidf"].transform([text])
        is_all_zero = getattr(vec, "nnz", 0) == 0
    except Exception:
        is_all_zero = False
    raw = pipe.predict([text])[0]
    proba = None
    try:
        proba = pipe.predict_proba([text])[0]
    except Exception:
        pass
    pred_name = label_names.get(int(raw), str(raw)) if isinstance(raw, (int, np.integer)) and label_names else str(raw)
    tl = text.lower()
    strong_neg = {"hate", "horrible", "awful", "terrible", "worst", "disgusting", "broken", "useless", "pathetic"}
    strong_pos = {"love", "awesome", "amazing", "excellent", "fantastic", "great", "perfect", "wonderful", "best"}
    if proba is not None and not is_all_zero:
        try:
            classes = list(pipe.classes_)
        except Exception:
            classes = [0, 1]
        prob_display = {}
        for cls, p in zip(classes, proba):
            name = label_names.get(int(cls), str(cls)) if label_names is not None else str(cls)
            prob_display[name] = float(p)
        pos_class = 1 if label_names and str(label_names.get(1, "")).lower().startswith("pos") else (classes[-1] if classes else 1)
        try:
            pos_index = classes.index(pos_class)
            p_pos = float(proba[pos_index])
        except ValueError:
            p_pos = float(proba[-1])
        final_label = "positive" if p_pos >= float(threshold) else "negative"
        # Rule-based override: if model says positive but strong negative cue present and no strong positive words, flip unless confidence very high
        if final_label == "positive" and strong_neg.intersection(tl.split()) and not strong_pos.intersection(tl.split()) and p_pos < 0.85:
            final_label = "negative"
            prob_display["override"] = "rule_neg"
        return {"final": final_label, "p_pos": p_pos, "probs": prob_display, "fallback": False}
    if is_all_zero:
        neg = {"worst", "terrible", "awful", "bad", "hate", "disappointed", "poor", "waste", "broken", "horrible"}
        pos = {"amazing", "love", "great", "good", "excellent", "fantastic", "awesome", "happy", "satisfied", "wonderful", "best"}
        tl = text.lower()
        score = sum(w in tl for w in pos) - sum(w in tl for w in neg)
        return {"final": ("positive" if score > 0 else ("negative" if score < 0 else pred_name)), "p_pos": None, "probs": None, "fallback": True}
    return {"final": pred_name, "p_pos": None, "probs": None, "fallback": False}

with st.sidebar:
    st.header("Data")
    source = st.radio("Source", ["Sample", "Upload", "URL"], index=0)
    df = pd.read_csv("sentiment_analyzer/sample_reviews.csv") if source == "Sample" else (
        load_csv(st.file_uploader("Upload CSV (text,label)", type=["csv"])) if source == "Upload" else (
            load_csv_from_url(
                st.text_input("CSV URL (public raw link)", value=""),
                nrows=int(st.number_input("Rows to load (0 = all)", min_value=0, max_value=2_000_000, value=50_000, step=5_000))
            )
        )
    )

if df.empty:
    st.info("Provide a CSV with columns: text,label (binary).")
    st.stop()

st.subheader("Preview")
st.dataframe(df.head(20), use_container_width=True)

cols = list(df.columns)
with st.expander("Select columns", expanded=True):
    text_col = st.selectbox("Text column", cols, index=0)
    label_col = st.selectbox("Label column", cols, index=1 if len(cols)>1 else 0)

X, y, label_names = prepare_data(df, text_col, label_col)

# Guard: need at least 2 classes
if pd.Series(y).nunique() < 2:
    st.error("Only one sentiment class present after preprocessing. Add more diverse labeled rows.")
    st.stop()

with st.sidebar:
    st.header("Training")
    test_size = st.slider("Test size", 0.1, 0.4, 0.2, step=0.05)
    max_features = st.slider("Max vocab", 1000, 50000, 10000, step=1000)
    C = st.slider("LogReg C", 0.01, 10.0, 1.0)
    max_rows_train = st.number_input("Max rows to train (0 = all)", min_value=0, max_value=2_000_000, value=50_000, step=5_000)
    show_debug = st.checkbox("Show debug info", value=False, help="Inspect tokens & probabilities for troubleshooting.")

# Limit rows for training if requested (useful for very large datasets)
if int(max_rows_train) > 0 and len(X) > int(max_rows_train):
    X = X.iloc[: int(max_rows_train)]
    y = pd.Series(y).iloc[: int(max_rows_train)]

# Show dataset stats
st.caption(dataset_stats(y))

X_train, X_test, y_train, y_test = stratified_split(X, y, test_size)

# Diagnostics: show class distribution pre/post split
train_counts = pd.Series(y_train).value_counts().to_dict()
test_counts = pd.Series(y_test).value_counts().to_dict()
if set(train_counts.keys()) != set(test_counts.keys()):
    st.info(f"Some classes missing in test split (train={train_counts}, test={test_counts}). Metrics may be partial.")

# Keep negation words in features (don't remove no/not/nor/never/n't)
pipe = make_pipeline(max_features=int(max_features), C=C)

with st.spinner("Training model..."):
    pipe.fit(X_train, y_train)

from sklearn.metrics import confusion_matrix, classification_report
acc, cm, cr = evaluate(pipe, X_test, y_test)

st.subheader("Metrics")
st.metric("Accuracy", f"{acc:.3f}")
st.subheader("Confusion matrix")
st.write(pd.DataFrame(cm))
st.subheader("Classification report")
st.text(cr)
st.caption(f"Train class counts: {train_counts} | Test class counts: {test_counts}")

st.subheader("Try it")
user_text = st.text_input("Enter text to analyze", value="I love this product!")
threshold = st.slider("Positive threshold", 0.1, 0.9, 0.5, step=0.05)
if user_text:
    if len(user_text.strip()) < 2:
        st.info("Type a longer sentence for a meaningful prediction.")
    else:
        try:
            out = try_predict(pipe, user_text, threshold, label_names)
            if out["p_pos"] is not None:
                st.write(f"Prediction: {out['final']} (p_pos={out['p_pos']:.3f}, threshold={threshold:.2f})")
                st.write(out["probs"]) 
            else:
                msg = " (lexicon fallback)" if out.get("fallback") else ""
                st.write(f"Prediction: {out['final']}{msg}")
            if show_debug:
                tfidf = pipe.named_steps.get("tfidf")
                if tfidf is not None:
                    analyzer = tfidf.build_analyzer()
                    tokens = analyzer(user_text)
                    vocab = tfidf.vocabulary_
                    present = [t for t in tokens if t in vocab]
                    st.caption(f"Tokens in vocab ({len(present)}): {present[:40]}")
                st.caption("Debug mode: If no tokens are in the vocab, vector is all zeros and fallback/low confidence may occur.")
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            if show_debug:
                import traceback, textwrap
                st.code(textwrap.dedent(traceback.format_exc())[-2000:])

