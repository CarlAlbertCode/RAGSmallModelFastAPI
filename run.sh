#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$PROJECT_DIR/.venv"
LOG_DIR="$PROJECT_DIR/logs"
API_LOG="$LOG_DIR/api.log"
OLLAMA_LOG="$LOG_DIR/ollama.log"
API_LOG_DISPLAY="logs/api.log"
OLLAMA_LOG_DISPLAY="logs/ollama.log"

cd "$PROJECT_DIR"

if [ ! -d "$VENV_DIR" ]; then
  echo "Missing .venv. Create it first:"
  echo "python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt"
  exit 1
fi

source "$VENV_DIR/bin/activate"

export OLLAMA_CHAT_MODEL="${OLLAMA_CHAT_MODEL:-tinyllama}"
export OLLAMA_EMBED_MODEL="${OLLAMA_EMBED_MODEL:-nomic-embed-text}"

mkdir -p "$LOG_DIR"

if ! command -v ollama >/dev/null 2>&1; then
  echo "ollama is not installed or not in PATH"
  exit 1
fi

# Start Ollama if needed.
if ! pgrep -f "ollama serve" >/dev/null 2>&1; then
  echo "Starting ollama serve..."
  nohup ollama serve > "$OLLAMA_LOG" 2>&1 &
  sleep 3
else
  echo "Ollama already running."
fi

echo "Checking models..."
if ! ollama list | grep -q "$OLLAMA_CHAT_MODEL"; then
  echo "Pulling chat model: $OLLAMA_CHAT_MODEL"
  ollama pull "$OLLAMA_CHAT_MODEL"
fi

if ! ollama list | grep -q "$OLLAMA_EMBED_MODEL"; then
  echo "Pulling embed model: $OLLAMA_EMBED_MODEL"
  ollama pull "$OLLAMA_EMBED_MODEL"
fi

# Restart the local API server.
if pgrep -f "uvicorn main:app" >/dev/null 2>&1; then
  echo "Restarting Uvicorn..."
  pkill -f "uvicorn main:app" || true
  sleep 2
fi

echo "Starting FastAPI on http://127.0.0.1:8000 ..."
nohup python -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload > "$API_LOG" 2>&1 &
sleep 3

# Check whether the docs page is reachable.
if command -v curl >/dev/null 2>&1; then
  if curl -fsS "http://127.0.0.1:8000/docs" >/dev/null 2>&1; then
    API_STATUS="up"
  else
    API_STATUS="down"
  fi
else
  API_STATUS="unknown"
fi

echo
echo "Started."
echo "FastAPI docs: http://127.0.0.1:8000/docs"
echo "API status: $API_STATUS"
echo "API logs: $API_LOG_DISPLAY"
echo "Ollama logs: $OLLAMA_LOG_DISPLAY"
echo
echo "To chat in this terminal:"
echo "python chat_api.py"
echo
echo "To watch reloads:"
echo "tail -f $API_LOG_DISPLAY"
