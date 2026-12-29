from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import httpx

from . import config as C
from .core import create_topic, answer_question
import json
from pathlib import Path

app = FastAPI(title="RAG AI Tutor", version="1.0")
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def home():
    return FileResponse("static/index.html")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Please upload a .pdf file.")
    content = await file.read()
    if len(content) > C.MAX_PDF_MB * 1024 * 1024:
        raise HTTPException(413, f"PDF must be smaller than {C.MAX_PDF_MB} MB.")
    if not content.startswith(b"%PDF"):
        raise HTTPException(400, "This file is not a valid PDF.")
    try:
        return create_topic(content)
    except ValueError as e:
        raise HTTPException(422, str(e))
    except (httpx.HTTPError, KeyError) as e:
        raise HTTPException(503, f"Ollama/model error: {e}. Check that Ollama is running and models are installed.")

class ChatRequest(BaseModel):
    topicId: str
    question: str = Field(min_length=2, max_length=500)

@app.post("/chat")
def chat_endpoint(body: ChatRequest):
    try:
        result = answer_question(body.topicId, body.question.strip())
        return result
    except ValueError as e:
        raise HTTPException(400, str(e))
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except httpx.HTTPError as e:
        raise HTTPException(503, f"Ollama error: {e}. Check Ollama and the model names.")

@app.get("/images/{topic_id}")
def images(topic_id: str):
    if not topic_id.isalnum():
        raise HTTPException(400, "Invalid topicId")
    if not (Path(C.DATA_DIR) / topic_id / "chunks.json").exists():
        raise HTTPException(404, "Unknown topicId")
    path = Path("data/images.json")
    items = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    return [
        {**item, "url": f"/static/images/{item['filename']}"}
        for item in items if (Path("static/images") / item["filename"]).is_file()
    ]
