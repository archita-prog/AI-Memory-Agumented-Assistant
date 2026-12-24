"""All settings in one place."""
import os

from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
MONGODB_DB = os.getenv("MONGODB_DB", "memory_assistant")

# Small ONNX model (about 90 MB), runs on CPU, no PyTorch needed
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

TOP_K = 3                   # memories put into the prompt
CANDIDATES = 8              # memories the extractor may update or delete
HISTORY_TURNS = 6           # recent turns sent as short-term context
DUPLICATE_THRESHOLD = 0.92  # merge a "new" fact this similar to an old one
MIN_RELEVANCE = 0.25
RECENCY_HALF_LIFE_H = 72

W_SIM, W_REC, W_IMP, W_MOOD = 0.55, 0.15, 0.20, 0.10
