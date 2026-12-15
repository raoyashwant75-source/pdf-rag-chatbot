"""Configuration settings for the PDF RAG Chatbot."""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from a .env file if present.
load_dotenv()

# Base project directories
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
VECTORSTORE_DIR = BASE_DIR / "vectorstore"

# Text splitting settings
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))

# Embedding model (HuggingFace Sentence Transformers)
EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_NAME",
    "sentence-transformers/all-MiniLM-L6-v2",
)

# Retrieval settings
TOP_K = int(os.getenv("TOP_K", "4"))

# Gemini LLM settings
GEMINI_MODEL_NAME = os.getenv("GEMINI_MODEL_NAME", "gemini-2.5-flash")


def get_gemini_api_key() -> str | None:
    """Return the configured Gemini API key from environment variables, if set."""
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if api_key:
        cleaned = api_key.strip()
        if cleaned and cleaned != "your_gemini_api_key_here":
            return cleaned
    return None


def ensure_directories(
    data_dir: Path = DATA_DIR,
    vectorstore_dir: Path = VECTORSTORE_DIR,
) -> None:
    """Ensure local data and vectorstore directories exist."""
    data_dir.mkdir(parents=True, exist_ok=True)
    vectorstore_dir.mkdir(parents=True, exist_ok=True)
