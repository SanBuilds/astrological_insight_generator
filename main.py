# importing the libraries
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from datetime import datetime
from dateutil import parser
from functools import lru_cache
import hashlib
import uvicorn
import google.generativeai as genai
import os
import chromadb
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
load_dotenv()
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
import requests
from langchain.text_splitter import RecursiveCharacterTextSplitter

genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
os.environ["GRPC_VERBOSITY"] = "NONE"
os.environ["GRPC_LOG_SEVERITY_LEVEL"] = "ERROR"

HF_API_KEY = os.getenv("HF_API_KEY")
MODEL_ID = "Helsinki-NLP/opus-mt-en-hi"

app = FastAPI(title="Astrological Insight Generator")

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
chroma_client = chromadb.Client()
collection = chroma_client.create_collection(name="astro_insights")

def load_corpus(file_path="insights.txt", chunk_size=500, chunk_overlap=50):
    """Load text file, chunk, embed, and store in Chroma vector DB."""
    
    # 1. Read file
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()
    
    # 2. Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    chunks = splitter.split_text(text)
    
    # 3. Embed chunks
    embeddings = embedding_model.encode(chunks).tolist()
    
    # 4. Store in Chroma
    ids = [f"doc_{i}" for i in range(len(chunks))]
    metadatas = [{"source": file_path} for _ in chunks]
    
    collection.add(
        documents=chunks,
        embeddings=embeddings,
        ids=ids,
        metadatas=metadatas
    )

load_corpus("insights.txt")

# --- Input to the API ---
class BirthInput(BaseModel):
    name: str
    birth_date: str
    birth_time: str = None
    birth_place: str = None
    language: str = "en"

# --- Output from the API ---
class InsightOutput(BaseModel):
    zodiac: str
    insight: str
    language: str

# --- Inferring zodiac sign from birth date ---
def infer_zodiac_from_date(date_str: str):
    date_obj = datetime.strptime(date_str, "%Y-%m-%d").date()
    month = date_obj.month
    day = date_obj.day

    if (month == 3 and day >= 21) or (month == 4 and day <= 19):
        return "Aries"
    elif (month == 4 and day >= 20) or (month == 5 and day <= 20):
        return "Taurus"
    elif (month == 5 and day >= 21) or (month == 6 and day <= 20):
        return "Gemini"
    elif (month == 6 and day >= 21) or (month == 7 and day <= 22):
        return "Cancer"
    elif (month == 7 and day >= 23) or (month == 8 and day <= 22):
        return "Leo"
    elif (month == 8 and day >= 23) or (month == 9 and day <= 22):
        return "Virgo"
    elif (month == 9 and day >= 23) or (month == 10 and day <= 22):
        return "Libra"
    elif (month == 10 and day >= 23) or (month == 11 and day <= 21):
        return "Scorpio"
    elif (month == 11 and day >= 22) or (month == 12 and day <= 21):
        return "Sagittarius"
    elif (month == 12 and day >= 22) or (month == 1 and day <= 19):
        return "Capricorn"
    elif (month == 1 and day >= 20) or (month == 2 and day <= 18):
        return "Aquarius"
    elif (month == 2 and day >= 19) or (month == 3 and day <= 20):
        return "Pisces"


def retrieve_with_rag(zodiac: str, top_k: int = 3) -> list[str]:
    """Retrieve top-k insights for a zodiac from vector store."""
    results = collection.query(
        query_texts=[zodiac],
        n_results=top_k,
    )
    return results["documents"][0]


def translate_text(text: str, target_language: str) -> str:
    """
    Translate English text to target language using Hugging Face Inference API.
    """
    if target_language == "en":
        return text

    headers = {"Authorization": f"Bearer {HF_API_KEY}"}
    payload = {
        "inputs": text,
        "parameters": {"tgt_lang": target_language}
    }

    response = requests.post(
        f"https://api-inference.huggingface.co/models/{MODEL_ID}",
        headers=headers,
        json=payload
    )

    if response.status_code == 200:
        return response.json()[0]["translation_text"]
    else:
        print(f"HF Inference API failed: {response.status_code}, {response.text}")
        return text


def generate_with_gemini(name: str, zodiac: str, context: str, language: str = "en") -> str:
    """Generate personalized insight using Gemini LLM and translate if needed."""
    prompt = f"""
    You are an expert astrologer.
    The user is {name}, and their zodiac sign is {zodiac} (the zodiac sign, not a person).
    Based on the following retrieved insights:
    {context}

    Generate a personalized daily astrological insight.
    Do NOT treat the zodiac as a person.
    Make it positive, concise (2-3 sentences), and in English.
    """

    model = genai.GenerativeModel("gemini-2.0-flash")
    response = model.generate_content(prompt)
    english_text = response.text.strip()

    if language != "en":
        return translate_text(english_text, language)

    return english_text



@app.post("/predict")
def predict(user: BirthInput):
    # Step 1: infer zodiac
    zodiac = infer_zodiac_from_date(user.birth_date)

    # Step 2: retrieve insights
    retrieved_snippets = retrieve_with_rag(zodiac, top_k=3)
    context = " ".join(retrieved_snippets)

    # Step 3: generate with Gemini
    insight = generate_with_gemini(user.name, zodiac, context, user.language)

    return {
        "zodiac": zodiac,
        "insight": insight,
        "language": user.language
    }


# --- Health check ---
@app.get("/health")
def health():
    return {"status": "ok"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)