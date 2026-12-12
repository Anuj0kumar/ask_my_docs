"""All settings in one place. Override any of them with environment variables or a .env file."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

DB_DIR = os.getenv("CHROMA_DB_DIR", str(ROOT_DIR / "data" / "chroma_db"))
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "ask_my_docs")
DEFAULT_PDF = ROOT_DIR / "data" / "raw" / "sample_climate_report.pdf"

LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL") or None  # None = local Ollama

API_KEY = os.getenv("API_KEY", "")
RATE_LIMIT = os.getenv("RATE_LIMIT", "10/minute")
