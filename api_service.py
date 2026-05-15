# api_service.py
import io
from utils import pdf_oku, gemini_ayristir
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

# Mini FastAPI — CV ayrıştırma servisi olarak çalışır
parse_app = FastAPI()
parse_app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@parse_app.post("/api/parse-cv")
async def parse_cv(file: UploadFile = File(...)):
    try:
        # Dosya içeriğini byte olarak oku
        contents = await file.read()

        # Baytları bir stream'e çevir; pdf_oku() .read() çağırır
        pdf_stream = io.BytesIO(contents)

        metin  = pdf_oku(pdf_stream)
        parsed = gemini_ayristir(metin)

        if not parsed:
            return {"error": "CV ayrıştırılamadı"}
        return parsed
    except Exception as e:
        return {"error": str(e)}


if __name__ == "__main__":
    uvicorn.run(parse_app, host="0.0.0.0", port=8001)