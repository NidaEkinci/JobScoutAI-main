import os
print("--- [1] Script Başladı ---")
import pandas as pd
from dotenv import load_dotenv
print("--- [2] Temel Kütüphaneler Yüklendi ---")
from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams, Distance,
    SparseVectorParams, SparseIndexParams,
    PointStruct
)
from sentence_transformers import SentenceTransformer
from fastembed import SparseTextEmbedding
print("--- [3] AI Kütüphaneleri Yüklendi ---")
load_dotenv()

client = QdrantClient(
    url=os.getenv("QDRANT_URL"),
    api_key=os.getenv("QDRANT_API_KEY"),
    timeout=60
)
print("--- [4] Dense Model Yükleniyor (Bekletebilir...) ---")
dense_model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
print("--- [5] Dense Model Hazır. ---")

print("--- [6] Sparse Model (BM25) Yükleniyor (İlk seferde 100MB+ indirir...) ---")
sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")
print("--- [7] Sparse Model Hazır. ---")

COLLECTION_NAME = "hybrit_job_postings"
CSV_PATH = "csv/postings_small.csv"  # klasör adını gerekirse düzeltin

# --- ADIM 1: CSV'den oku ---
print("📂 CSV okunuyor...")
df = pd.read_csv(CSV_PATH)
print(f"✅ {len(df)} ilan yüklendi.")
print(f"   Sütunlar: {df.columns.tolist()}")  # hangi sütunların geldiğini görmek için

# --- ADIM 2: Koleksiyon oluştur ---
print("🏗️ Yeni hibrit koleksiyon oluşturuluyor...")
client.create_collection(
    collection_name=COLLECTION_NAME,
    vectors_config={
        "dense": VectorParams(size=384, distance=Distance.COSINE)
    },
    sparse_vectors_config={
        "sparse": SparseVectorParams(
            index=SparseIndexParams(on_disk=False)
        )
    }
)
print("✅ Koleksiyon oluşturuldu.")

# --- ADIM 3: Vektörle ve yükle ---
print("🚀 Vektörler hesaplanıyor ve yükleniyor...")

points = []
for i, row in df.iterrows():
    # CSV'nizdeki sütun adlarına göre burası değişebilir
    job_id = int(row['job_id'])
    title = str(row.get('title', ''))
    description = str(row.get('description', ''))
    company = str(row.get('company', ''))
    location = str(row.get('location', ''))
    
    metin = f"{title} {description}"

    dense_vec = dense_model.encode(metin).tolist()
    sparse_result = list(sparse_model.embed([metin]))[0]

    points.append(PointStruct(
        id=i,
        vector={
            "dense": dense_vec,
            "sparse": {
                "indices": sparse_result.indices.tolist(),
                "values": sparse_result.values.tolist()
            }
        },
        payload={
            "job_id": job_id,
            "title": title,
            "company": company,
            "location": location,
            "description": description
        }
    ))

    if (i + 1) % 50 == 0:
        print(f"  ... {i + 1}/{len(df)} işlendi")

# Batch yükle
BATCH_SIZE = 100
for i in range(0, len(points), BATCH_SIZE):
    batch = points[i:i + BATCH_SIZE]
    client.upsert(collection_name=COLLECTION_NAME, points=batch)
    print(f"  ✅ {min(i + BATCH_SIZE, len(points))}/{len(points)} yüklendi")

print("\n🎉 Tamamlandı! hybrit_job_postings koleksiyonu hazır.")