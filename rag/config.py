
from pathlib import Path
import os
from dotenv import load_dotenv

# Main project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load project environment variables
load_dotenv(BASE_DIR / ".env", override=True)

# Document directories
PDF_DIR = BASE_DIR / "data" / "pdfs"
URLS_FILE = BASE_DIR / "data" / "urls.txt"

# Vector database storage
STORAGE_DIR = BASE_DIR / "storage"
CHROMA_DIR = STORAGE_DIR / "chroma"

# Chunk storage for BM25
CHUNKS_FILE = STORAGE_DIR / "chunks.json"

# Groq API configuration
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()

GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-120b"
).strip()

# Embedding model
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
).strip()

# Number of chunks retrieved
TOP_K = int(os.getenv("TOP_K", "6"))

# Create required directories
PDF_DIR.mkdir(parents=True, exist_ok=True)
STORAGE_DIR.mkdir(parents=True, exist_ok=True)

# Validate configuration
if not GROQ_API_KEY:
    print("WARNING: GROQ_API_KEY is missing.")

print(f"Groq model configured: {GROQ_MODEL}")
