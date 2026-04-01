#!/bin/bash
# ──────────────────────────────────────────────
#  LearnLens — startup script
#  Usage: bash start.sh [--no-venv]
# ──────────────────────────────────────────────
set -e

BLUE='\033[0;34m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; NC='\033[0m'

echo -e "${BLUE}"
echo "  _                       _                    "
echo " | |    ___  __ _ _ __ _ \ | ___ _ __  ___    "
echo " | |   / _ \/ _\` | '__| \`\`\\| / _ \ '_ \/ __|"
echo " | |__|  __/ (_| | |  | |\\  |  __/ | | \__ \\"
echo " |_____\\___|\\__,_|_|  |_| \\_|\\___|_| |_|___/"
echo -e "${NC}"
echo "  AI Study Assistant — Full RAG Backend"
echo ""

USE_VENV=1
if [ "${1:-}" = "--no-venv" ]; then
  USE_VENV=0
fi

# ── Check Python ──────────────────────────────
if ! command -v python3 &>/dev/null; then
  echo -e "${RED}✗ Python 3 not found. Please install Python 3.9+${NC}"
  exit 1
fi

cd "$(dirname "$0")/backend"

# ── .env file ─────────────────────────────────
if [ ! -f .env ]; then
  if [ -f .env.example ]; then
    cp .env.example .env
    echo -e "${YELLOW}⚠  Created .env from .env.example"
    echo -e "   Please edit backend/.env and add your ANTHROPIC_API_KEY${NC}"
    echo ""
  fi
fi

# Load .env
if [ -f .env ]; then
  export $(grep -v '^#' .env | grep -v '^$' | xargs)
fi

# ── Check API key ─────────────────────────────
if [ -z "$ANTHROPIC_API_KEY" ] || [ "$ANTHROPIC_API_KEY" = "sk-ant-..." ]; then
  echo -e "${RED}✗ ANTHROPIC_API_KEY not set in backend/.env${NC}"
  echo "  Get your key at: https://console.anthropic.com"
  exit 1
fi

echo -e "${GREEN}✓ API key found${NC}"

if [ "$USE_VENV" -eq 1 ]; then
  # ── Virtual env ─────────────────────────────
  if [ -d venv ] && [ ! -x venv/bin/python3 ]; then
    echo -e "${YELLOW}⚠ Existing virtual environment looks broken. Recreating it...${NC}"
    rm -rf venv
  fi

  if [ -d venv ] && ! venv/bin/python3 -c "import venv" >/dev/null 2>&1; then
    echo -e "${YELLOW}⚠ Existing virtual environment is unusable. Recreating it...${NC}"
    rm -rf venv
  fi

  if [ ! -d venv ]; then
    echo "Creating virtual environment…"
    python3 -m venv venv
  fi

  source venv/bin/activate
else
  echo -e "${YELLOW}⚠ Running without a virtual environment. Packages will install into your user Python environment.${NC}"
fi

PYTHON_BIN="python3"
PIP_PREFIX=()
if [ "$USE_VENV" -eq 1 ]; then
  PYTHON_BIN="python"
else
  PIP_PREFIX=(--user)
fi

required_modules=(
  fastapi
  uvicorn
  multipart
  pydantic
  anthropic
  chromadb
  openai
  requests
  bs4
  lxml
  sentence_transformers
  dotenv
)

optional_modules=(
  fitz
)

missing_required=$("$PYTHON_BIN" - <<'PY'
import importlib.util
mods = [
    "fastapi",
    "uvicorn",
    "multipart",
    "pydantic",
    "anthropic",
    "chromadb",
    "openai",
    "requests",
    "bs4",
    "lxml",
    "sentence_transformers",
    "dotenv",
]
missing = [m for m in mods if importlib.util.find_spec(m) is None]
print(" ".join(missing))
PY
)

missing_optional=$("$PYTHON_BIN" - <<'PY'
import importlib.util
mods = ["fitz"]
missing = [m for m in mods if importlib.util.find_spec(m) is None]
print(" ".join(missing))
PY
)

pip_install() {
  "$PYTHON_BIN" -m pip install "${PIP_PREFIX[@]}" "$@"
}

can_reach_pypi() {
  "$PYTHON_BIN" - <<'PY'
import socket
try:
    socket.gethostbyname("pypi.org")
    print("yes")
except Exception:
    print("no")
PY
}

# ── Install deps ──────────────────────────────
echo "Installing dependencies (first run may take 2–3 min)…"
if [ -n "$missing_required" ] || [ -n "$missing_optional" ]; then
  if [ "$(can_reach_pypi)" != "yes" ]; then
    echo -e "${RED}✗ Missing Python dependencies and cannot reach PyPI from this machine.${NC}"
    echo "  Missing required modules: ${missing_required:-none}"
    echo "  Missing optional modules: ${missing_optional:-none}"
    echo "  Connect to the internet and rerun this script, or preinstall the packages manually."
    exit 1
  fi

  pip_install -q --upgrade pip

  if [ -n "$missing_required" ]; then
    echo "Installing required Python packages…"
    pip_install -q fastapi uvicorn python-multipart pydantic anthropic chromadb openai \
      requests beautifulsoup4 lxml sentence-transformers python-dotenv
  else
    echo "Required Python packages already installed."
  fi

  if [ -n "$missing_optional" ]; then
    pip_install -q PyMuPDF 2>/dev/null || echo "  PyMuPDF optional — PDF parsing may use fallback"
    pip_install -q yt-dlp 2>/dev/null  || echo "  yt-dlp optional — needed for YouTube/video URLs"
  else
    echo "Optional PDF support already installed."
    pip_install -q yt-dlp 2>/dev/null  || echo "  yt-dlp optional — needed for YouTube/video URLs"
  fi
else
  echo "Python dependencies already installed."
fi
# Whisper needs torch — skip in CI
# pip install -q openai-whisper 2>/dev/null || echo "  whisper optional — needed for audio transcription"

echo ""
echo -e "${GREEN}✓ Dependencies ready${NC}"
echo ""
echo -e "${BLUE}Starting LearnLens on http://localhost:8000${NC}"
echo "  → Open your browser to: http://localhost:8000"
echo "  → API docs at:          http://localhost:8000/docs"
echo "  Press Ctrl+C to stop"
echo ""

# ── Start server ──────────────────────────────
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
