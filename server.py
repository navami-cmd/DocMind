import io
import re
import threading
from collections import OrderedDict
from pathlib import Path
from typing import List

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from rag.chunker import chunk_pages
from rag.generator import build_prompt
from rag.index import Index
from rag.llm import generate, provider_name
from rag.loader import load_pdf

BASE_DIR = Path(__file__).resolve().parent
MAX_FILES = 5
MAX_MB = 25
MAX_CHUNKS = 8000
MAX_SESSIONS = 30
MIN_SCORE = 0.25
SID_RE = re.compile(r"^[A-Za-z0-9-]{8,64}$")

app = FastAPI(title="Marginalia", docs_url="/api/docs", redoc_url=None)

# One private library per browser session, kept in memory (oldest evicted first).
sessions = OrderedDict()
lock = threading.Lock()


def check_sid(sid):
    if not SID_RE.match(sid or ""):
        raise HTTPException(400, "Invalid session id.")


@app.get("/")
def home():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/api/health")
def health():
    return {"status": "ok", "llm": provider_name()}


@app.get("/api/session")
def session_info(x_session_id: str = Header(...)):
    check_sid(x_session_id)
    with lock:
        s = sessions.get(x_session_id)
    if not s:
        return {"ready": False}
    return {"ready": True, "files": s["files"], "passages": s["passages"]}


@app.post("/api/upload")
def upload(
    files: List[UploadFile] = File(...),
    chunk_size: int = Form(200),
    x_session_id: str = Header(...),
):
    check_sid(x_session_id)
    if not files:
        raise HTTPException(400, "Please choose at least one PDF.")
    if len(files) > MAX_FILES:
        raise HTTPException(400, f"Please upload at most {MAX_FILES} files at a time.")
    chunk_size = max(100, min(chunk_size, 400))

    chunks, names = [], []
    for f in files:
        name = f.filename or "document.pdf"
        if not name.lower().endswith(".pdf"):
            raise HTTPException(400, f"“{name}” is not a PDF.")
        data = f.file.read()
        if len(data) > MAX_MB * 1024 * 1024:
            raise HTTPException(413, f"“{name}” is larger than {MAX_MB} MB.")
        try:
            pages = load_pdf(io.BytesIO(data))
        except Exception:
            raise HTTPException(400, f"Couldn’t read “{name}”. Is it a valid PDF?")
        chunks += chunk_pages(pages, name, chunk_size, chunk_size // 5)
        names.append(name)

    if not chunks:
        raise HTTPException(422, "No readable text found. Scanned PDFs need OCR.")
    if len(chunks) > MAX_CHUNKS:
        raise HTTPException(413, "These documents are too large. Try fewer or smaller PDFs.")

    index = Index(chunks)
    with lock:
        sessions[x_session_id] = {"index": index, "files": names, "passages": len(chunks)}
        sessions.move_to_end(x_session_id)
        while len(sessions) > MAX_SESSIONS:
            sessions.popitem(last=False)
    return {"files": names, "passages": len(chunks)}


class AskBody(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    mode: str = "hybrid"
    rerank: bool = True
    k: int = Field(4, ge=1, le=10)


@app.post("/api/ask")
def ask(body: AskBody, x_session_id: str = Header(...)):
    check_sid(x_session_id)
    if body.mode not in {"hybrid", "vector", "keyword"}:
        raise HTTPException(400, "Unknown search mode.")
    with lock:
        s = sessions.get(x_session_id)
    if not s:
        raise HTTPException(404, "Your library is empty. Upload a PDF first.")

    results = s["index"].search(body.question, k=body.k, mode=body.mode, rerank=body.rerank)
    best = max((r["vector_score"] for r in results), default=0.0)

    if best < MIN_SCORE:
        return {"found": False, "answer": "I couldn’t find this in your documents.",
                "sources": results, "best": best, "llm_note": None}

    answer, note = None, None
    try:
        answer = generate(build_prompt(body.question, results))
        if answer is None:
            note = "No language model is connected, so here are the best matching passages."
    except Exception:
        note = "The language model isn’t reachable right now, so here are the best matching passages."
    return {"found": True, "answer": answer, "sources": results, "best": best, "llm_note": note}
