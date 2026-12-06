# app.py
# Streamlit web app.  Run:  streamlit run app.py

import json
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from utils import clean_text

MODEL_DIR = Path("model")
HISTORY_FILE = Path("data") / "history.csv"
HISTORY_COLUMNS = ["time", "news_preview", "prediction", "confidence"]

st.set_page_config(page_title="Fake News Detector", page_icon="📰")


# ---------- Model load (ek hi baar, cache me) ----------
@st.cache_resource
def load_model():
    model = joblib.load(MODEL_DIR / "model.joblib")
    vectorizer = joblib.load(MODEL_DIR / "vectorizer.joblib")
    return model, vectorizer


def load_history():
    if HISTORY_FILE.exists():
        return pd.read_csv(HISTORY_FILE)
    return pd.DataFrame(columns=HISTORY_COLUMNS)


def save_history(row):
    df = pd.concat([load_history(), pd.DataFrame([row])], ignore_index=True)
    df.to_csv(HISTORY_FILE, index=False)


# ---------- Page header ----------
st.title("📰 Fake News Detection System")
st.caption("Machine Learning (TF-IDF + Logistic Regression) se news text ka analysis")

if not (MODEL_DIR / "model.joblib").exists():
    st.error("Model nahi mila. Pehle terminal me `python train_model.py` chalao.")
    st.stop()

model, vectorizer = load_model()

tab_predict, tab_history = st.tabs(["🔍 Predict", "📊 History & Analytics"])

# ---------- Tab 1: Predict ----------
with tab_predict:
    news_text = st.text_area("News text yahan paste karo:", height=220,
                             placeholder="Poora news article ya paragraph paste karo...")

    if st.button("Predict", type="primary"):
        cleaned = clean_text(news_text)
        word_count = len(cleaned.split())

        if word_count < 20:
            st.warning("Kam se kam 20 words ka news text daalo, tabhi model acchi tarah analyse kar payega.")
        else:
            vec = vectorizer.transform([cleaned])
            pred = model.predict(vec)[0]
            proba = model.predict_proba(vec)[0]
            label = "Real" if pred == 1 else "Fake"
            confidence = round(float(max(proba)) * 100, 2)

            if label == "Real":
                st.success(f"Prediction: **Real News** (likely)")
            else:
                st.error(f"Prediction: **Fake News** (likely)")

            st.metric("Model confidence", f"{confidence}%")
            st.progress(int(confidence))
            st.info(
                "⚠️ Ye sirf model ka **estimate** hai, fact-check nahi. Model sirf writing pattern "
                "dekhta hai, ye nahi ki khabar sach me sahi hai ya nahi. "
                "Important khabar ko hamesha trusted sources se verify karo."
            )

            save_history({
                "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "news_preview": news_text.strip()[:80].replace("\n", " "),
                "prediction": label,
                "confidence": confidence,
            })

# ---------- Tab 2: History & Analytics ----------
with tab_history:
    history = load_history()

    if history.empty:
        st.write("Abhi koi prediction nahi hui hai.")
    else:
        total = len(history)
        real_count = int((history["prediction"] == "Real").sum())
        fake_count = int((history["prediction"] == "Fake").sum())

        c1, c2, c3 = st.columns(3)
        c1.metric("Total predictions", total)
        c2.metric("Real", real_count)
        c3.metric("Fake", fake_count)

        st.bar_chart(pd.DataFrame({"count": [real_count, fake_count]}, index=["Real", "Fake"]))

        st.subheader("Prediction history")
        st.dataframe(history.iloc[::-1], width="stretch")  # latest upar

        if st.button("🗑️ Clear history"):
            HISTORY_FILE.unlink(missing_ok=True)
            st.rerun()

# ---------- Sidebar: model info ----------
metrics_file = MODEL_DIR / "metrics.json"
if metrics_file.exists():
    with open(metrics_file) as f:
        m = json.load(f)
    st.sidebar.header("Model performance (test data)")
    st.sidebar.write(f"Accuracy: {m['accuracy']*100:.2f}%")
    st.sidebar.write(f"Precision: {m['precision']*100:.2f}%")
    st.sidebar.write(f"Recall: {m['recall']*100:.2f}%")
    st.sidebar.write(f"F1-score: {m['f1_score']*100:.2f}%")
    st.sidebar.caption("Ye numbers is dataset par hain. Real duniya ki news par kam ho sakte hain.")
