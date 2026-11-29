"""SMS Spam Detector: Streamlit web app (AIC354 Assignment 4, Abdul Muqeet).

Loads the TF-IDF pipeline trained in SMS_Spam_Detection.ipynb. If the saved model cannot be
loaded (e.g. scikit-learn version mismatch) and data/sms_spam.csv exists, it retrains the same pipeline.
"""
import os
import re

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

MODEL_PATH = "model/spam_model.joblib"
DATA_PATH = "data/sms_spam.csv"

st.set_page_config(page_title="SMS Spam Detector", page_icon="📩", layout="centered")


def clean_text(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).lower()).strip()


def make_tfidf():
    return TfidfVectorizer(ngram_range=(1, 2), max_features=10000, min_df=2, sublinear_tf=True,
                           token_pattern=r"(?u)\b\w+\b|[£$€%]")


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    try:
        b = joblib.load(MODEL_PATH)
        return b["pipeline"], b["model_name"], b["cv_f1"], b["cv_recall"], b["cv_precision"]
    except Exception:
        if not os.path.exists(DATA_PATH):
            raise
        df = pd.read_csv(DATA_PATH)
        df = df[df["lang"] == "english"].drop_duplicates("text")
        X = df["text"].apply(clean_text).tolist()
        y = (df["labels"] == "spam").astype(int).to_numpy()
        pipe = Pipeline([("tfidf", make_tfidf()), ("clf", MultinomialNB(alpha=0.1))]).fit(X, y)
        return pipe, "Multinomial Naive Bayes (retrained)", float("nan"), float("nan"), float("nan")


def spam_score(pipe, msg):
    x = clean_text(msg)
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "predict_proba"):
        return float(pipe.predict_proba([x])[0][1])
    return float(1 / (1 + np.exp(-2 * pipe.decision_function([x])[0])))


def word_weights(pipe):
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "coef_"):
        return clf.coef_.ravel()
    if hasattr(clf, "feature_log_prob_"):
        return clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
    return None


def top_words(pipe, msg, k=8):
    w = word_weights(pipe)
    if w is None:
        return [], []
    tfidf = pipe.named_steps["tfidf"]
    vec = tfidf.transform([clean_text(msg)])
    feats = tfidf.get_feature_names_out()
    contrib = sorted(((feats[i], vec[0, i] * w[i]) for i in vec.nonzero()[1]), key=lambda kv: kv[1])
    spam = [t for t, c in contrib[::-1][:k] if c > 0]
    ham = [t for t, c in contrib[:k] if c < 0]
    return spam, ham


EXAMPLES = {
    "Prize scam (likely SPAM)": "WINNER!! You have won a £1000 prize. Call 09061701461 now to claim. Claim code KL341. Valid 12 hours only.",
    "Promo offer (likely SPAM)": "Congratulations! Free entry to our weekly draw, text WIN to 80086 now. T&Cs apply, 18+",
    "Friend message (likely HAM)": "Hey, are we still meeting for lunch at 1? Let me know if you want me to book the table.",
}

pipe, model_name, cv_f1, cv_rec, cv_prec = load_model()

st.title("📩 SMS Spam Detector")
st.caption("Paste an English SMS. A TF-IDF + machine learning model predicts whether it is SPAM or HAM (legitimate).")

choice = st.selectbox("Try an example (optional)", ["(write my own)"] + list(EXAMPLES))
msg = st.text_area("SMS message", value=EXAMPLES.get(choice, ""), height=130, key=f"m_{choice}")

if st.button("Check message", type="primary"):
    if len(msg.split()) < 3:
        st.warning("Please enter a message with at least 3 words.")
    else:
        p = spam_score(pipe, msg)
        if p >= 0.5:
            st.error(f"Prediction: **SPAM**  (confidence {p:.0%})")
        else:
            st.success(f"Prediction: **HAM / legitimate**  (confidence {1 - p:.0%})")
        st.progress(min(max(p, 0.0), 1.0), text=f"Spam score: {p:.2f}")
        s_w, h_w = top_words(pipe, msg)
        if s_w or h_w:
            c1, c2 = st.columns(2)
            c1.markdown("**Words pushing towards SPAM**  \n" + (", ".join(s_w) or "-"))
            c2.markdown("**Words pushing towards HAM**  \n" + (", ".join(h_w) or "-"))

with st.expander("About this model"):
    m = "" if np.isnan(cv_f1) else (f" 10-fold CV on the spam class: F1 **{cv_f1:.1%}**, "
                                    f"precision **{cv_prec:.1%}**, recall **{cv_rec:.1%}**.")
    st.markdown(
        f"* Model: **{model_name}** on TF-IDF features (words and word pairs).{m}\n"
        "* Trained on 5,156 unique English SMS messages (about 12% spam).\n"
        "* **Limitations:** the data is an older SMS collection, so modern phishing texts may be missed; "
        "English only. This is an educational demo, not a security product."
    )
