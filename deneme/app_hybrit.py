import streamlit as st
import fitz
import re
import os
import numpy as np
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()
st.set_page_config(page_title="JobScout AI", page_icon="🎯", layout="wide")

@st.cache_resource
def load_resources():
    model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
    client = QdrantClient(
        url=os.getenv("QDRANT_URL"),
        api_key=os.getenv("QDRANT_API_KEY"),
        timeout=60
    )
    return model, client

model, client = load_resources()

# --- Temizlik ve PDF fonksiyonları (değişmedi) ---
def cv_temizle_master(ham_metin):
    temiz = ham_metin.replace('\n', ' ')
    temiz = re.sub(r'(?<= )[A-ZİıĞğÜüŞşÖöçÇ] (?=[A-ZİıĞğÜüŞşÖöçÇ] )', lambda m: m.group(0).strip(), temiz)
    temiz = re.sub(r'([A-ZİıĞğÜüŞşÖöçÇ]) (?=[A-ZİıĞğÜüŞşÖöçÇ]\b)', r'\1', temiz)
    temiz = re.sub(r'\s+', ' ', temiz)
    return temiz.strip()

def pdf_oku(uploaded_file):
    text_list = []
    with fitz.open(stream=uploaded_file.read(), filetype="pdf") as doc:
        for page in doc:
            width = page.rect.width
            middle_line = width / 2.5
            blocks = page.get_text("blocks")
            left_col, right_col = [], []
            for b in blocks:
                x0 = b[0]
                (left_col if x0 < middle_line else right_col).append(b)
            for col in (sorted(left_col, key=lambda b: b[1]),
                        sorted(right_col, key=lambda b: b[1])):
                for b in col:
                    if b[4].strip():
                        text_list.append(b[4].strip())
    return cv_temizle_master("\n".join(text_list))

# --- Hibrit Arama: Semantik + TF-IDF Re-ranking ---
def hibrit_ara(cv_metni: str, max_results: int, semantic_pool: int = 50):
    
    # 1. Qdrant'tan semantik olarak en yakın 50 ilanı çek
    sorgu_vektoru = model.encode(cv_metni).tolist()
    
    semantic_hits = client.query_points(
        collection_name="job_postings",
        query=sorgu_vektoru,
        limit=semantic_pool,
        with_payload=True
    ).points

    if not semantic_hits:
        return []

    # 2. TF-IDF için metinleri hazırla
    # CV + tüm ilan metinleri birlikte vektöre çevrilir (ortak kelime uzayı için)
    ilan_metinleri = [
        f"{h.payload.get('title', '')} {h.payload.get('description', '')}"
        for h in semantic_hits
    ]

    tum_metinler = [cv_metni] + ilan_metinleri  # CV her zaman index 0

    vectorizer = TfidfVectorizer(
        sublinear_tf=True,     # TF'yi log ölçeğe alır, uzun metinleri dengeler
        min_df=1,
        ngram_range=(1, 2)     # Tek kelime + ikili kelime grupları
    )
    tfidf_matrix = vectorizer.fit_transform(tum_metinler)

    cv_vektoru = tfidf_matrix[0]         # CV vektörü
    ilan_vektorleri = tfidf_matrix[1:]   # İlan vektörleri

    tfidf_skorlar = cosine_similarity(cv_vektoru, ilan_vektorleri).flatten()

    # 3. Skorları normalize et (0-1 arası) ve birleştir
    def normalize(arr):
        min_val, max_val = arr.min(), arr.max()
        if max_val - min_val == 0:
            return np.zeros_like(arr)
        return (arr - min_val) / (max_val - min_val)

    semantic_skorlar = np.array([h.score for h in semantic_hits])
    semantic_norm = normalize(semantic_skorlar)
    tfidf_norm = normalize(tfidf_skorlar)

    # Ağırlıklar: %60 semantik, %40 TF-IDF (ihtiyaca göre ayarlanabilir)
    SEMANTIC_AGIRLIK = 0.6
    TFIDF_AGIRLIK = 0.4
    birlesik_skor = (SEMANTIC_AGIRLIK * semantic_norm) + (TFIDF_AGIRLIK * tfidf_norm)

    # 4. Sırala ve en iyi N'i döndür
    sirali_indexler = np.argsort(birlesik_skor)[::-1][:max_results]

    sonuclar = []
    for idx in sirali_indexler:
        sonuclar.append({
            "payload": semantic_hits[idx].payload,
            "semantic_skor": float(semantic_norm[idx]),
            "tfidf_skor": float(tfidf_norm[idx]),
            "birlesik_skor": float(birlesik_skor[idx])
        })

    return sonuclar

# --- Arayüz ---
st.title("🚀 JobScout AI")
st.markdown("### CV'nizi Analiz Edelim ve En Uygun İlanları Bulalım")

with st.sidebar:
    st.header("⚙️ Ayarlar")
    max_results = st.slider("Kaç ilan listelensin?", 1, 10, 3)
    semantic_pool = st.slider("Semantik havuz büyüklüğü", 10, 100, 50, step=10,
                               help="TF-IDF'e girecek aday ilan sayısı. Artırmak kaliteyi artırır, yavaşlatır.")
    st.info("Semantik benzerlik + TF-IDF kelime eşleşmesi birlikte çalışır.")

uploaded_file = st.file_uploader("CV'nizi PDF olarak yükleyin", type=["pdf"])

if uploaded_file:
    with st.spinner("🧠 CV analiz ediliyor..."):
        temiz_cv = pdf_oku(uploaded_file)

        with st.expander("🔍 CV'niz Nasıl Okundu?"):
            st.info("Aşağıdaki metni kontrol ederek doğruluğunu teyit edebilirsiniz.")
            st.text_area("Okunan Ham Metin:", value=temiz_cv, height=300)

        sonuclar = hibrit_ara(temiz_cv, max_results, semantic_pool)

    st.success(f"Analiz tamamlandı! En uygun {len(sonuclar)} ilan bulundu.")

    for s in sonuclar:
        p = s["payload"]

        with st.container():
            st.divider()
            col1, col2 = st.columns([1, 4])

            with col1:
                st.metric("Birleşik Skor", f"{s['birlesik_skor']:.2f}")
                # Detay skorları küçük göster
                st.caption(f"🧠 Semantik: {s['semantic_skor']:.2f}")
                st.caption(f"📝 TF-IDF:   {s['tfidf_skor']:.2f}")

            with col2:
                st.subheader(p.get('title', 'Başlık Belirtilmemiş'))
                st.write(f"**🏢 Şirket:** {p.get('company')} | **📍 Konum:** {p.get('location', 'Belirtilmemiş')}")

                with st.expander("İş Tanımı Detaylarını Gör"):
                    st.write(p.get('description', 'Açıklama mevcut değil.'))
else:
    st.warning("Devam etmek için lütfen bir PDF dosyası yükleyin.")