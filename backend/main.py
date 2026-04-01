"""
LearnLens Backend — FastAPI + RAG Pipeline
Run: uvicorn main:app --reload --port 8000
"""
import os, uuid, json, tempfile
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from rag import ingest_text, ingest_pdf, ingest_url, ingest_audio_video, ingest_zip, query_chunks
from llm import generate_study_guide, generate_quiz, chat_with_context, find_resources, extract_image_text
from dotenv import load_dotenv
load_dotenv()
app = FastAPI(title="LearnLens API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend static files
frontend_path = Path(__file__).parent.parent / "frontend"
if frontend_path.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_path)), name="static")

# In-memory session store  { session_id -> { chunks, study_guide, quiz, resources } }
sessions: dict = {}


# ──────────────────────────── MODELS ────────────────────────────

class IngestURLRequest(BaseModel):
    url: str
    content_type: str  # pdf | video | audio | article | topic

class QueryRequest(BaseModel):
    session_id: str
    question: str
    history: list = []

class QuizAnswerRequest(BaseModel):
    session_id: str
    question_index: int
    selected_option: int


# ──────────────────────────── ROUTES ────────────────────────────

@app.get("/")
async def root():
    idx = frontend_path / "index.html"
    if idx.exists():
        return FileResponse(str(idx))
    return {"status": "LearnLens API is running. Open /static/index.html"}


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/api/ingest/file")
async def ingest_file_route(
    file: UploadFile = File(...),
    content_type: str = Form("pdf"),
):
    """Upload a PDF / audio / video / image / zip file."""
    session_id = str(uuid.uuid4())
    suffix = Path(file.filename).suffix.lower()

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        if content_type == "pdf" or suffix == ".pdf":
            chunks = ingest_pdf(tmp_path, session_id)
        elif content_type == "image" or suffix in (".png", ".jpg", ".jpeg", ".webp", ".gif"):
            text = extract_image_text(tmp_path, file.filename)
            chunks = ingest_text(text, session_id)
        elif content_type == "zip" or suffix == ".zip":
            chunks = ingest_zip(tmp_path, session_id)
        elif content_type in ("audio", "video") or suffix in (".mp3", ".mp4", ".wav", ".m4a", ".webm"):
            chunks = ingest_audio_video(tmp_path, session_id, is_url=False)
        else:
            text = Path(tmp_path).read_text(errors="ignore")
            chunks = ingest_text(text, session_id)

        os.unlink(tmp_path)
        source_label = file.filename
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return await _build_session(session_id, chunks, source_label, content_type)


@app.post("/api/ingest/url")
async def ingest_url_route(req: IngestURLRequest):
    """Ingest from a URL, YouTube link, or plain topic string."""
    session_id = str(uuid.uuid4())

    try:
        if req.content_type == "topic":
            chunks = ingest_text(f"Topic to study: {req.url}", session_id)
        elif req.content_type in ("video", "audio"):
            chunks = ingest_audio_video(req.url, session_id, is_url=True)
        else:
            chunks = ingest_url(req.url, session_id)
        source_label = req.url
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return await _build_session(session_id, chunks, source_label, req.content_type)


async def _build_session(session_id, chunks, source_label, content_type):
    """Common: generate study guide + quiz + resources, store session."""
    # Use first ~40 chunks (~20k tokens) as primary context for LLM calls
    full_text = "\n\n".join(chunks[:40])

    try:
        study_guide = generate_study_guide(full_text, source_label)
        quiz        = generate_quiz(full_text, study_guide.get("topics", []))
        resources   = find_resources(
            study_guide.get("title", source_label),
            study_guide.get("topics", []),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM error: {e}")

    sessions[session_id] = {
        "chunks": chunks,
        "source": source_label,
        "content_type": content_type,
        "study_guide": study_guide,
        "quiz": quiz,
        "resources": resources,
    }

    return {
        "session_id": session_id,
        "study_guide": study_guide,
        "quiz": quiz,
        "resources": resources,
        "chunk_count": len(chunks),
    }


@app.post("/api/chat")
async def chat(req: QueryRequest):
    """RAG-grounded chat: retrieves relevant chunks, then answers."""
    session = sessions.get(req.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found. Please ingest content first.")

    relevant_chunks = query_chunks(req.question, req.session_id, k=6)
    context = "\n\n---\n\n".join(relevant_chunks)

    answer = chat_with_context(
        question=req.question,
        context=context,
        history=req.history,
        study_guide=session["study_guide"],
    )
    return {"answer": answer, "chunks_used": len(relevant_chunks)}


@app.post("/api/quiz/evaluate")
async def evaluate_quiz(req: QuizAnswerRequest):
    """Evaluate a quiz answer and return explanation."""
    session = sessions.get(req.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    quiz = session["quiz"]
    if req.question_index >= len(quiz):
        raise HTTPException(status_code=400, detail="Question index out of range")

    q = quiz[req.question_index]
    is_correct = req.selected_option == q["correct"]

    return {
        "is_correct": is_correct,
        "correct_index": q["correct"],
        "explanation": q["explanation"],
        "correct_option": q["options"][q["correct"]],
    }


@app.get("/api/session/{session_id}")
async def get_session(session_id: str):
    session = sessions.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    return {
        "study_guide": session["study_guide"],
        "quiz": session["quiz"],
        "resources": session["resources"],
        "chunk_count": len(session["chunks"]),
    }
