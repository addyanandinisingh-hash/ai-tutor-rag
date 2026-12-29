import httpx
import numpy as np
from . import config as C

def embed(texts: list[str]) -> np.ndarray:
    response = httpx.post(
        f"{C.OLLAMA_URL}/api/embed",
        json={"model": C.EMBED_MODEL, "input": texts},
        timeout=180,
    )
    response.raise_for_status()
    vectors = np.asarray(response.json()["embeddings"], dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return vectors / norms

def chat(system: str, user: str) -> str:
    response = httpx.post(
        f"{C.OLLAMA_URL}/api/chat",
        json={
            "model": C.CHAT_MODEL,
            "stream": False,
            "options": {"temperature": 0.2},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        },
        timeout=180,
    )
    response.raise_for_status()
    return response.json()["message"]["content"].strip()
