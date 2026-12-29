import os

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen2.5-coder:7b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "mxbai-embed-large")
TOP_K = int(os.getenv("TOP_K", "4"))
MIN_SIM = float(os.getenv("MIN_SIM", "0.35"))
IMG_MIN_SIM = float(os.getenv("IMG_MIN_SIM", "0.35"))
DATA_DIR = os.getenv("DATA_DIR", "data")
MAX_PDF_MB = int(os.getenv("MAX_PDF_MB", "20"))
