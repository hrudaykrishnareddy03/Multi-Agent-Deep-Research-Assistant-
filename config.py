import os
from dotenv import load_dotenv
load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
CHROMA_DIR = "chroma_store"


def make_llm(api_key=None):
    return ChatGoogleGenerativeAI(
        model=MODEL,
        max_retries=4,
        google_api_key=api_key or os.environ.get("GOOGLE_API_KEY"),
    )


def make_embeddings(api_key=None):
    return GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=api_key or os.environ.get("GOOGLE_API_KEY"),
    )