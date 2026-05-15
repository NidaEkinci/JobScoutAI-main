#utils.py
import fitz
import re
import json
import os
from google import genai
from dotenv import load_dotenv

load_dotenv()


# --- Temizlik ve PDF ---
def cv_temizle_master(ham_metin):
    temiz = ham_metin.replace('\n', ' ')
    temiz = re.sub(r'(?<= )[A-ZİıĞğÜüŞşÖöçÇ] (?=[A-ZİıĞğÜüŞşÖöçÇ] )', lambda m: m.group(0).strip(), temiz)
    temiz = re.sub(r'([A-ZİıĞğÜüŞşÖöçÇ]) (?=[A-ZİıĞğÜüŞşÖöçÇ]\b)', r'\1', temiz)
    temiz = re.sub(r'\s+', ' ', temiz)
    return temiz.strip()


def pdf_oku(uploaded_file):
    """
    Streamlit UploadedFile veya herhangi bir .read() destekleyen stream kabul eder.
    """
    # Streamlit'in UploadedFile'ı veya BytesIO gibi stream nesnelerini destekler.
    # fitz.open(stream=...) bytes bekler, .read() ile alıyoruz.
    file_bytes = uploaded_file.read()

    text_list = []
    with fitz.open(stream=file_bytes, filetype="pdf") as doc:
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


# Gemini client
gemini_client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))


# --- Gemini API ---
def gemini_ayristir(cv_metni: str) -> dict:
    prompt = f"""
    Sen profesyonel bir İK veri analiz uzmanısın. 
    Aşağıda sana verilen CV metnini analiz et ve bilgileri TAM OLARAK şu JSON formatında döndür.
    Eğer bir bilgi CV'de yoksa, o alanı boş string ("") veya boş liste ([]) olarak bırak. 
    LÜTFEN sadece JSON döndür, açıklama yapma.

    İstenen JSON Formatı:
    {{
        "name": "Adayın Adı Soyadı",
        "email": "E-posta adresi",
        "phone": "Telefon numarası",
        "graduation_status": "Öğrenci veya Mezun veya Yüksek Lisans",
        "university": "Üniversite adı",
        "department": "Bölüm adı",
        "graduation_year": "Mezuniyet yılı",
        "gpa": "Not ortalaması",
        "skills": [{{ "name": "Yetenek", "level": "Başlangıç/Orta/İleri" }}],
        "cert_links": [],
        "company": "Son çalıştığı şirket",
        "position": "Son pozisyonu",
        "github": "GitHub profil linki",
        "linkedin": "LinkedIn profil linki",
        "work_model": "Remote veya Hibrit veya Ofis",
        "military": "Yapıldı veya Muaf veya Tecilli veya Yükümlü Değil",
        "driving_license": false
    }}

    CV METNİ:
    {cv_metni}
    """

    try:
        response = gemini_client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt
        )
        # Gemini bazen cevabı ```json ... ``` bloklarına sarar, onları temizleyelim
        clean = response.text.replace("```json", "").replace("```", "").strip()
        return json.loads(clean)
    except Exception as e:
        print(f"Gemini AI Parsing Hatası: {e}")
        return None