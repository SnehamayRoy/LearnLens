# LearnLens — AI Personalized Study Assistant

Full-stack RAG-powered study tool. Upload PDFs, images, ZIP archives, audio/video files, paste source links, or type a topic. LearnLens extracts the content, builds a study guide, creates a quiz, recommends further resources, and answers follow-up questions grounded in the ingested material.

---

## Architecture

```
Frontend (HTML/JS)
      │  HTTP
      ▼
FastAPI Backend
      │
      ├── Ingestion Pipeline
      │     ├── PDF     → PyMuPDF
      │     ├── Image   → Gemini vision text extraction
      │     ├── ZIP     → supported files extracted and merged
      │     ├── URL     → BeautifulSoup
      │     ├── Video   → yt-dlp + Whisper
      │     └── Topic   → direct text
      │
      ├── RAG Pipeline
      │     ├── Chunker       (500-token sliding window)
      │     ├── Embedder      (local sentence-transformers)
      │     └── Vector Store  (ChromaDB, local persistent)
      │
      └── LLM Layer (Gemini)
            ├── Study guide generator
            ├── Quiz generator
            ├── RAG-grounded chat
            └── Resource recommender
```

---

## Quick Start

### 1. Get your API key
Create a Gemini API key and copy your `GEMINI_API_KEY`.

### 2. Run the start script
```bash
# Clone / unzip the project
cd learnlens

# Make startup script executable
chmod +x start.sh

# Run — installs everything automatically
bash start.sh
```

If you want to skip virtualenv entirely:

```bash
bash start.sh --no-venv
```

If you see a `python3-venv` or broken virtualenv error, remove the old environment and rerun:

```bash
rm -rf backend/venv
bash start.sh
```

### 3. Edit backend/.env
```env
GEMINI_API_KEY=AIza-YOUR_KEY_HERE

# Optional model override
GEMINI_MODEL=gemini-2.0-flash

# Optional — real web search for resource recommendations
TAVILY_API_KEY=tvly-YOUR_TAVILY_KEY
```

### 4. Open your browser
```
http://localhost:8000
```

If you start Uvicorn on another port, open that same port in the browser. Example:

```bash
python3 -m uvicorn main:app --reload --port 8001
```

Then open:

```text
http://localhost:8001
```

---

## Manual Setup (without start.sh)

```bash
cd backend
pip3 install --user -r requirements.txt
cp .env.example .env               # then edit .env

python3 -m uvicorn main:app --reload --port 8000
```

Then visit the same port served by Uvicorn, for example `http://localhost:8000`.

---

## How To Test

### 1. Start the backend

```bash
cd backend
python3 -m uvicorn main:app --reload --port 8000
```

If port `8000` is busy:

```bash
python3 -m uvicorn main:app --reload --port 8001
```

Then open the same port in the browser.

### 2. Check the health route

Open:

```text
http://localhost:8000/health
```

Expected response:

```json
{"status":"ok"}
```

### 3. Test the main product flow

Use the web app and try these paths:

- Upload a PDF and confirm you get:
  - a study summary
  - key topics
  - quiz questions
  - recommended resources
  - working chat responses
- Paste a PDF URL and confirm it is parsed like an uploaded PDF
- Upload an image and confirm visible educational text is extracted
- Upload a ZIP archive containing text or PDF files and confirm content is merged into one study session
- Paste a topic and confirm the app still generates a study guide and quiz

### 4. Test quiz evaluation

- Open the Quiz tab
- Answer one correct option and one incorrect option
- Confirm the app shows:
  - correct/incorrect state
  - explanation
  - updated score

### 5. Test chat

- Open the Chat tab
- Ask a question directly about the uploaded content
- Confirm the answer is grounded in the study material and not empty

### 6. API smoke tests

You can also test the backend directly:

```bash
curl http://localhost:8000/health
```

For a file upload:

```bash
curl -X POST http://localhost:8000/api/ingest/file \
  -F "file=@/path/to/file.pdf" \
  -F "content_type=pdf"
```

For a topic:

```bash
curl -X POST http://localhost:8000/api/ingest/url \
  -H "Content-Type: application/json" \
  -d '{"url":"Operating Systems Scheduling","content_type":"topic"}'
```

### 7. What to do if something fails

- If the browser shows `Failed to fetch`, make sure you opened the frontend from the same port as the backend
- If startup fails on a missing package, install the dependency and rerun

---

## File Structure

```
learnlens/
├── start.sh                    ← one-command startup
├── frontend/
│   └── index.html              ← complete single-file frontend
└── backend/
    ├── main.py                 ← FastAPI app + routes
    ├── rag.py                  ← ingestion, chunking, embedding, retrieval
    ├── llm.py                  ← all Gemini API calls
    ├── requirements.txt
    ├── .env.example
    └── .chromadb/              ← auto-created, vector store data
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/ingest/file` | Upload PDF/audio/video/image/zip |
| POST | `/api/ingest/url` | Ingest from URL or topic string |
| POST | `/api/chat` | RAG-grounded chat |
| POST | `/api/quiz/evaluate` | Evaluate a quiz answer |
| GET  | `/api/session/{id}` | Retrieve session data |
| GET  | `/docs` | Interactive API docs (Swagger) |

---

## Content Type Support

| Type | How it works |
|------|-------------|
| **PDF** | PyMuPDF extracts text page by page |
| **PDF URL** | Downloads the PDF and parses it like an uploaded PDF |
| **Image** | Gemini vision extracts visible educational text and labels |
| **ZIP archive** | Extracts supported text-bearing files such as TXT, MD, HTML, JSON, CSV, and PDF |
| **Article / URL** | BeautifulSoup scrapes main content |
| **YouTube / Video** | yt-dlp downloads audio → Whisper transcribes |
| **Audio file** | Whisper transcribes locally |
| **Topic** | Gemini generates content from knowledge (no URL needed) |

---

## Embedding Options

LearnLens uses local `sentence-transformers` (`all-MiniLM-L6-v2`) for embeddings.
Gemini is used for study generation, quiz generation, chat, and image understanding.

---

## Optional Enhancements

### Real web search for resources
Install and set `TAVILY_API_KEY` in `.env`, then update `llm.py`:

```python
from tavily import TavilyClient
client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
results = client.search(f"{title} tutorial", max_results=6)
```

### Better audio transcription
```bash
pip install openai-whisper torch
# Uses local Whisper "base" model — change to "small" or "medium" for accuracy
```

### Persistent sessions (Redis)
Replace the in-memory `sessions` dict in `main.py` with a Redis client for multi-process / production use.

---

## Requirements

- Python 3.9+
- 2 GB RAM (4 GB recommended for local Whisper)
- Gemini API key (required)
- sentence-transformers available locally for embeddings

---

## Hackathon Notes

- Sessions are in-memory — restart clears all data
- ChromaDB persists to `.chromadb/` on disk between restarts
- The frontend uses the same origin as the served page, with optional `?api=http://host:port` override
- For deployment: set `GEMINI_API_KEY` as an environment variable and run behind nginx/gunicorn
