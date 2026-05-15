import os
import pandas as pd
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer
import time
    
# .env dosyasındaki değişkenleri yükle    
load_dotenv()
# Değişkenleri os.getenv ile çek
URL = os.getenv("QDRANT_URL")
API_KEY = os.getenv("QDRANT_API_KEY")

print("Model yükleniyor...")
model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

# 2. Qdrant'a bağlanalım
client = QdrantClient(url=URL, api_key=API_KEY)

# 3. Koleksiyonu sıfırdan oluşturalım
collection_name = "job_postings"
client.recreate_collection(
    collection_name=collection_name,
    vectors_config=VectorParams(size=384, distance=Distance.COSINE),
)

# 4. Veriyi okuyalım
df = pd.read_csv("csv/postings_small.csv")

print(f"{len(df)} ilan vektörleştiriliyor...")

batch_size = 50 # Her seferde 50 ilan gönderiyoruz
points = []
start_time = time.time()

for idx, row in df.iterrows():
    # Metni vektöre çevir
    # title + description birleştirerek daha zengin bir arama yapısı kuralım
    text_content = f"{row['title']} {row['description']}"
    vector = model.encode(text_content).tolist()
    
    # Veriyi Qdrant formatına sok
    point = PointStruct(
        id=idx,
        vector=vector,
        payload={
            "job_id": int(row['job_id']),
            "title": row['title'],
            "company": str(row['company_name']),
            "location": str(row['location']),
            "description": str(row['description'])[:1000] # RAM için metni sınırladık
        }
    )
    points.append(point)

    # Batch dolduğunda buluta gönder
    if len(points) >= batch_size:
        client.upsert(collection_name=collection_name, points=points)
        points = [] # Belleği boşalt
        print(f"> {idx} ilan buluta gönderildi...")

# Kalan son verileri gönder
if points:
    client.upsert(collection_name=collection_name, points=points)

end_time = time.time()
print(f"--- BAŞARILI! ---")
print(f"Süre: {round(end_time - start_time, 2)} saniye.")