import streamlit as st
import os
import numpy as np
import requests
import json
from dotenv import load_dotenv
from urllib.parse import quote

from utils import pdf_oku, gemini_ayristir

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

TALENTPORT_API = os.getenv("TALENTPORT_API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="JobScout AI — GTE",
    page_icon="🎯",
    layout="wide"
)

# ---------------------------
# MODEL (LAZY + SAFE)
# ---------------------------

_model = None

def get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(
            "Alibaba-NLP/gte-multilingual-base",
            trust_remote_code=True
        )
        _model.max_seq_length = 512

    return _model


# ---------------------------
# CV PROCESS
# ---------------------------

def metni_kirp(text, max_length=500):
    text = text.replace("\x00", " ").strip()

    model = get_model()
    tokenizer = model.tokenizer

    tokens = tokenizer(
        text,
        max_length=max_length,
        truncation=True,
        return_tensors=None
    )

    return tokenizer.decode(tokens["input_ids"], skip_special_tokens=True)


# ---------------------------
# API
# ---------------------------

def api_ara(cv_text, limit=100):
    cv_text = metni_kirp(cv_text)
    model = get_model()

    vector = model.encode(
        cv_text,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).tolist()

    try:
        r = requests.post(
            f"{TALENTPORT_API}/api/jobs/search",
            json={"vector": vector, "limit": limit},
            timeout=30
        )
        r.raise_for_status()
        return r.json().get("jobs", [])
    except Exception as e:
        st.error(f"API hatası: {e}")
        return []


# ---------------------------
# RERANK
# ---------------------------

def tfidf_rerank(cv_text, jobs, top_k):
    if not jobs:
        return []

    texts = [cv_text] + [f"{j['title']} {j['description']}" for j in jobs]

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    matrix = vectorizer.fit_transform(texts)

    scores = cosine_similarity(matrix[0], matrix[1:]).flatten()

    def norm(x):
        if x.max() - x.min() == 0:
            return np.zeros_like(x)
        return (x - x.min()) / (x.max() - x.min())

    semantic = norm(np.array([j.get("score", 0) for j in jobs]))
    tfidf = norm(scores)

    final = 0.4 * semantic + 0.6 * tfidf

    idx = np.argsort(final)[::-1][:top_k]

    return [
        {
            **jobs[i],
            "score_final": float(final[i]),
            "semantic": float(semantic[i]),
            "tfidf": float(tfidf[i])
        }
        for i in idx
    ]


# ---------------------------
# UI
# ---------------------------

st.title("🚀 JobScout AI — GTE Edition")

with st.sidebar:
    top_k = st.slider("Kaç sonuç?", 1, 10, 3)
    st.info("GTE multilingual model")

file = st.file_uploader("PDF CV yükle", type=["pdf"])

if file:

    with st.spinner("CV okunuyor..."):
        cv = pdf_oku(file).replace("\x00", " ").strip()

    st.text_area("CV", cv, height=250)

    with st.spinner("İlanlar aranıyor..."):
        jobs = api_ara(cv)
        results = tfidf_rerank(cv, jobs, top_k)

    with st.spinner("AI analiz..."):
        ai = gemini_ayristir(cv)

    if not results:
        st.warning("İlan bulunamadı")
        st.stop()

    st.success(f"{len(results)} sonuç bulundu")

    for j in results:
        st.divider()

        col1, col2 = st.columns([1, 4])

        with col1:
            st.metric("Skor", f"{j['score_final']:.2f}")
            st.caption(f"Semantic: {j['semantic']:.2f}")
            st.caption(f"TF-IDF: {j['tfidf']:.2f}")

        with col2:
            st.subheader(j.get("title"))
            st.write(f"🏢 {j.get('company')} | 📍 {j.get('location')}")

            base = os.getenv("TALENTPORT_URL", "http://localhost:5173")

            apply_url = (
                f"{base}/apply?job_id={j.get('id')}"
                f"&job_title={quote(j.get('title',''))}"
            )

            detail_url = f"{base}/jobs/{j.get('id')}"

            if ai:
                apply_url += f"&data={quote(json.dumps(ai, ensure_ascii=False))}"

            st.link_button("🚀 Başvur", apply_url)
            st.link_button("📄 Detay", detail_url)

else:
    st.info("PDF yükle ve başla")