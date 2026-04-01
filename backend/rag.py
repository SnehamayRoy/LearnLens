"""
rag.py — Ingestion + Retrieval pipeline
Handles: PDF, URL/article, audio/video (via yt-dlp + Whisper), plain text
Vector store: ChromaDB (local, no server needed)
Embeddings: OpenAI text-embedding-3-small  (or local sentence-transformers as fallback)
"""
import os, re, hashlib
from pathlib import Path
from typing import List

import chromadb
from chromadb.config import Settings

# ── Embedding backend ──────────────────────────────────────────
# Priority: OpenAI → sentence-transformers (local fallback)
_OPENAI_KEY = os.getenv("OPENAI_API_KEY", "")
_USE_OPENAI_EMBED = bool(_OPENAI_KEY)

if _USE_OPENAI_EMBED:
    from openai import OpenAI as _OAI
    _oai = _OAI(api_key=_OPENAI_KEY)

    def _embed(texts: List[str]) -> List[List[float]]:
        resp = _oai.embeddings.create(
            model="text-embedding-3-small",
            input=texts,
        )
        return [d.embedding for d in resp.data]
else:
    # Local fallback — no API key required
    from sentence_transformers import SentenceTransformer as _ST
    _st_model = _ST("all-MiniLM-L6-v2")

    def _embed(texts: List[str]) -> List[List[float]]:
        return _st_model.encode(texts, show_progress_bar=False).tolist()


# ── ChromaDB setup ─────────────────────────────────────────────
_CHROMA_DIR = Path(__file__).parent / ".chromadb"
_CHROMA_DIR.mkdir(exist_ok=True)

_chroma_client = chromadb.PersistentClient(
    path=str(_CHROMA_DIR),
    settings=Settings(anonymized_telemetry=False),
)


def _get_collection(session_id: str):
    """Each session gets its own ChromaDB collection."""
    safe = re.sub(r"[^a-zA-Z0-9_-]", "_", session_id)
    return _chroma_client.get_or_create_collection(
        name=f"ll_{safe}",
        metadata={"hnsw:space": "cosine"},
    )


# ── Text chunking ──────────────────────────────────────────────
def _chunk_text(text: str, chunk_size: int = 500, overlap: int = 80) -> List[str]:
    """
    Simple recursive character splitter.
    Tries to split on paragraph → sentence → word boundaries.
    """
    text = text.strip()
    if not text:
        return []

    # Split on double newlines first (paragraphs)
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]

    chunks, current = [], ""
    for para in paragraphs:
        if len(current) + len(para) + 1 <= chunk_size:
            current = (current + "\n\n" + para).strip()
        else:
            if current:
                chunks.append(current)
            # Para itself might be too long — split by sentence
            if len(para) <= chunk_size:
                current = para
            else:
                sentences = re.split(r"(?<=[.!?])\s+", para)
                for sent in sentences:
                    if len(current) + len(sent) + 1 <= chunk_size:
                        current = (current + " " + sent).strip()
                    else:
                        if current:
                            chunks.append(current)
                        current = sent[:chunk_size]

    if current:
        chunks.append(current)

    # Add overlap: prepend last `overlap` chars of previous chunk
    overlapped = []
    for i, chunk in enumerate(chunks):
        if i > 0:
            tail = chunks[i - 1][-overlap:]
            chunk = tail + " " + chunk
        overlapped.append(chunk.strip())

    return overlapped


# ── Store chunks in ChromaDB ───────────────────────────────────
def _store_chunks(chunks: List[str], session_id: str) -> List[str]:
    if not chunks:
        return []

    col = _get_collection(session_id)
    embeddings = _embed(chunks)
    ids = [hashlib.md5(f"{session_id}_{i}".encode()).hexdigest() for i in range(len(chunks))]

    col.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=chunks,
        metadatas=[{"index": i} for i in range(len(chunks))],
    )
    return chunks


# ── Public: query ──────────────────────────────────────────────
def query_chunks(question: str, session_id: str, k: int = 6) -> List[str]:
    """Embed the question and return top-k similar chunks."""
    col = _get_collection(session_id)
    if col.count() == 0:
        return []

    q_embed = _embed([question])[0]
    results = col.query(
        query_embeddings=[q_embed],
        n_results=min(k, col.count()),
    )
    return results["documents"][0] if results["documents"] else []


# ── Ingest: plain text ─────────────────────────────────────────
def ingest_text(text: str, session_id: str) -> List[str]:
    chunks = _chunk_text(text)
    return _store_chunks(chunks, session_id)


# ── Ingest: PDF ────────────────────────────────────────────────
def ingest_pdf(file_path: str, session_id: str) -> List[str]:
    """Extract text from PDF using PyMuPDF."""
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(file_path)
        pages = []
        for page in doc:
            pages.append(page.get_text("text"))
        doc.close()
        full_text = "\n\n".join(pages)
    except ImportError:
        # Fallback: pdfminer
        try:
            from pdfminer.high_level import extract_text as _extract
            full_text = _extract(file_path)
        except ImportError:
            raise RuntimeError(
                "PDF parsing requires either PyMuPDF or pdfminer.six. "
                "Install: pip install PyMuPDF"
            )

    if not full_text.strip():
        raise ValueError("Could not extract text from PDF. It may be image-based — try OCR.")

    chunks = _chunk_text(full_text)
    return _store_chunks(chunks, session_id)


# ── Ingest: URL / article ──────────────────────────────────────
def ingest_url(url: str, session_id: str) -> List[str]:
    """Scrape article text from a URL."""
    try:
        import requests
        from bs4 import BeautifulSoup

        headers = {"User-Agent": "Mozilla/5.0 (LearnLens/1.0)"}
        resp = requests.get(url, headers=headers, timeout=15)
        resp.raise_for_status()

        soup = BeautifulSoup(resp.text, "html.parser")

        # Remove boilerplate
        for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form"]):
            tag.decompose()

        # Try to find main content area
        main = (
            soup.find("article")
            or soup.find("main")
            or soup.find(id=re.compile(r"content|main|article", re.I))
            or soup.find(class_=re.compile(r"content|main|article|post|body", re.I))
            or soup.body
        )

        text = main.get_text(separator="\n", strip=True) if main else soup.get_text(separator="\n", strip=True)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()

        if len(text) < 200:
            raise ValueError("Extracted text too short — page may require JavaScript or login.")

    except ImportError:
        raise RuntimeError("URL ingestion requires: pip install requests beautifulsoup4")

    chunks = _chunk_text(text)
    return _store_chunks(chunks, session_id)


# ── Ingest: audio / video ──────────────────────────────────────
def ingest_audio_video(source: str, session_id: str, is_url: bool = True) -> List[str]:
    """
    Download (if URL) and transcribe audio/video using OpenAI Whisper.
    Supports YouTube URLs, direct video/audio file URLs, and local files.
    """
    import tempfile, subprocess

    transcript_text = ""

    if is_url:
        # Use yt-dlp to download audio track
        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                out_path = os.path.join(tmp_dir, "audio.%(ext)s")
                cmd = [
                    "yt-dlp",
                    "--extract-audio",
                    "--audio-format", "mp3",
                    "--audio-quality", "5",
                    "--output", out_path,
                    "--quiet",
                    source,
                ]
                subprocess.run(cmd, check=True, capture_output=True, timeout=120)

                mp3_files = list(Path(tmp_dir).glob("*.mp3"))
                if not mp3_files:
                    raise ValueError("yt-dlp did not produce an audio file")

                transcript_text = _whisper_transcribe(str(mp3_files[0]))
        except FileNotFoundError:
            raise RuntimeError("yt-dlp not found. Install: pip install yt-dlp")
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"yt-dlp failed: {e.stderr.decode()[:500]}")
    else:
        # Local file
        transcript_text = _whisper_transcribe(source)

    if not transcript_text.strip():
        raise ValueError("Transcription produced no text.")

    chunks = _chunk_text(transcript_text)
    return _store_chunks(chunks, session_id)


def _whisper_transcribe(audio_path: str) -> str:
    """Transcribe with openai-whisper (local model)."""
    try:
        import whisper
        model = whisper.load_model("base")  # base is fast; use "small" for better accuracy
        result = model.transcribe(audio_path)
        return result["text"]
    except ImportError:
        # Fallback to OpenAI Whisper API
        if not _OPENAI_KEY:
            raise RuntimeError(
                "Audio transcription requires either the 'openai-whisper' package "
                "(pip install openai-whisper) or an OPENAI_API_KEY."
            )
        from openai import OpenAI
        client = OpenAI(api_key=_OPENAI_KEY)
        with open(audio_path, "rb") as f:
            resp = client.audio.transcriptions.create(model="whisper-1", file=f)
        return resp.text
