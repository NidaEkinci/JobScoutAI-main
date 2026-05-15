import streamlit as st
import fitz  # PyMuPDF
import re
import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

# --- 1. AYARLAR VE SİSTEMİ YÜKLEME ---
load_dotenv()

st.set_page_config(page_title="JobScout AI", page_icon="🎯", layout="wide")

@st.cache_resource
def load_resources():
    # Model ve Client'ı bir kez yükleyip bellekte tutar
    model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
    client = QdrantClient(
        url=os.getenv("QDRANT_URL"), 
        api_key=os.getenv("QDRANT_API_KEY"),
        timeout=60 # Mobil internet ve yavaş bağlantılar için timeout'u artırdık
    )
    return model, client

model, client = load_resources()

# --- 2. TEMİZLİK VE PDF FONKSİYONLARI ---
def cv_temizle_master(ham_metin):
    temiz = ham_metin.replace('\n', ' ')
    # Ayrık harf birleştirme (B İ L G İ -> BİLGİ)
    temiz = re.sub(r'(?<= )[A-ZİıĞğÜüŞşÖöçÇ] (?=[A-ZİıĞğÜüŞşÖöçÇ] )', lambda m: m.group(0).strip(), temiz)
    temiz = re.sub(r'([A-ZİıĞğÜüŞşÖöçÇ]) (?=[A-ZİıĞğÜüŞşÖöçÇ]\b)', r'\1', temiz)
    temiz = re.sub(r'\s+', ' ', temiz)
    return temiz.strip()

def pdf_oku(uploaded_file):
    text_list = []
    with fitz.open(stream=uploaded_file.read(), filetype="pdf") as doc:
        for page in doc:
            # Sayfanın genişliğini alıyoruz (genelde 595 birimdir)
            # Ortadan bölmek için orta noktayı buluyoruz
            width = page.rect.width
            middle_line = width / 2.5  # Sidebar genelde 1/3'lük kısımdadır, 2.5 veya 3 denenebilir
            
            blocks = page.get_text("blocks")
            
            # Blokları iki sepete ayırıyoruz
            left_column = []
            right_column = []
            
            for b in blocks:
                x0, y0, x1, y1, text, block_no, block_type = b
                
                # Eğer bloğun başlangıç noktası orta çizginin solundaysa
                if x0 < middle_line:
                    left_column.append(b)
                else:
                    right_column.append(b)
            
            # Kendi içlerinde yukarıdan aşağıya (y0) sıralıyoruz
            left_column.sort(key=lambda b: b[1])
            right_column.sort(key=lambda b: b[1])
            
            # Önce sol sütun metinlerini ekle
            for b in left_column:
                if b[4].strip():
                    text_list.append(b[4].strip())
                    
            # Sonra sağ sütun metinlerini ekle
            for b in right_column:
                if b[4].strip():
                    text_list.append(b[4].strip())

        final_text = "\n".join(text_list)
    return cv_temizle_master(final_text)


# --- 3. ARAYÜZ TASARIMI ---
st.title("🚀 JobScout AI")
st.markdown("### CV'nizi Analiz Edelim ve En Uygun İlanları Bulalım")

# Sol Panel (Sidebar)
with st.sidebar:
    st.header("⚙️ Ayarlar")
    max_results = st.slider("Kaç ilan listelensin?", 1, 10, 3)
    st.info("Bu sistem vektör tabanlı anlamsal eşleşme kullanarak ilanları bulur.")

# Ana Ekran
uploaded_file = st.file_uploader("CV'nizi PDF olarak yükleyin", type=["pdf"])

if uploaded_file:
    with st.spinner("🧠 Yapay zeka CV'nizi okuyor ve analiz ediyor..."):
        # PDF Oku ve Temizle
        temiz_cv = pdf_oku(uploaded_file)
        
        # --- YENİ EKLENEN KISIM: OKUMA KONTROLÜ ---
        with st.expander("🔍 CV'niz Nasıl Okundu? (Sistem Görünümü)"):
            st.info("Aşağıdaki metni kontrol ederek doğruluğunu teyit edebilirsiniz.")
            st.text_area("Okunan Ham Metin:", value=temiz_cv, height=300)
        # ------------------------------------------

        # Vektöre Çevir
        sorgu_vektoru = model.encode(temiz_cv).tolist()
        
        # Qdrant'ta Ara
        search_result = client.query_points(
            collection_name="job_postings",
            query=sorgu_vektoru,
            limit=max_results,
            with_payload=True
        ).points


    # Sonuçları Göster
    st.success(f"Analiz tamamlandı! En uygun {len(search_result)} ilan bulundu.")
    
    for i, hit in enumerate(search_result):  #for hit in search_result:
        p = hit.payload
        score = hit.score * 100
        
        # İlan Kartı Tasarımı
        with st.container():
            st.divider()
            col1, col2 = st.columns([1, 4])
            
            with col1:
                st.metric("Eşleşme", f"%{score:.1f}")
            
            with col2:
                st.subheader(p.get('title', 'Başlık Belirtilmemiş'))
                st.write(f"**🏢 Şirket:** {p.get('company')} | **📍 Konum:** {p.get('location', 'Belirtilmemiş')}")
                
                with st.expander("İş Tanımı Detaylarını Gör"):
                    st.write(p.get('description', 'Açıklama mevcut değil.'))

else:
    st.warning("Devam etmek için lütfen bir PDF dosyası yükleyin.")