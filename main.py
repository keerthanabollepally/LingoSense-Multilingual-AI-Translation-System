from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from transformers import MarianMTModel, MarianTokenizer
from sentence_transformers import SentenceTransformer
import faiss
import pandas as pd
import torch
import speech_recognition as sr

# ✅ Create FastAPI app
app = FastAPI()

# ✅ Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ✅ Load Translation Models
en_hi_tokenizer = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-hi")
en_hi_model = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-en-hi")
hi_en_tokenizer = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-hi-en")
hi_en_model = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-hi-en")

# ✅ Load Sentence Embedding Model (for FAISS Search)
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

# ✅ Load FAISS index and dataset
faiss_index = faiss.read_index("C:\\Users\\SAI CHARAN RAJU\\OneDrive\\Desktop\\BHASHINII\\hindi_english.index")
df = pd.read_csv("C:\\Users\\SAI CHARAN RAJU\\OneDrive\\Desktop\\BHASHINII\\scraped_hindi_data (1).csv")

# ✅ Translation Endpoints
@app.get("/translate/en-hi")
async def translate_en_hi(text: str):
    try:
        with torch.no_grad():
            inputs = en_hi_tokenizer(text, return_tensors="pt", padding=True, truncation=True)
            translated = en_hi_model.generate(**inputs)
            translation = en_hi_tokenizer.batch_decode(translated, skip_special_tokens=True)
        return {"english": text, "hindi": translation[0]}
    except Exception as e:
        return {"error": str(e)}

@app.get("/translate/hi-en")
async def translate_hi_en(text: str):
    try:
        with torch.no_grad():
            inputs = hi_en_tokenizer(text, return_tensors="pt", padding=True, truncation=True)
            translated = hi_en_model.generate(**inputs)
            translation = hi_en_tokenizer.batch_decode(translated, skip_special_tokens=True)
        return {"hindi": text, "english": translation[0]}
    except Exception as e:
        return {"error": str(e)}

# ✅ FAISS Search Endpoint
@app.get("/faiss/search")
async def faiss_search(query: str, k: int = 5):
    try:
        # Embed query using sentence-transformer
        query_vector = embedding_model.encode([query])
        query_vector = query_vector.astype('float32')  # FAISS needs float32

        # Search in FAISS
        distances, indices = faiss_index.search(query_vector, k)

        results = []
        for idx in indices[0]:
            if idx < len(df):
                result = df.iloc[idx]["hindi_translation"]  # Adjust if your CSV column name is different
                results.append(result)

        return {"query": query, "results": results}
    except Exception as e:
        return {"error": str(e)}

# ✅ Speech-to-Text Endpoint
@app.get("/speech-to-text")
async def speech_to_text(lang: str = "en-US"):
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        print("Listening...")
        try:
            recognizer.adjust_for_ambient_noise(source)
            audio = recognizer.listen(source, timeout=5)
            text = recognizer.recognize_google(audio, language=lang)
            return {"text": text}
        except sr.UnknownValueError:
            return {"error": "Could not understand the speech."}
        except sr.RequestError:
            return {"error": "Speech recognition service is unavailable."}
        except Exception as e:
            return {"error": str(e)}
