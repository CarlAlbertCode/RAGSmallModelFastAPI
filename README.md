# RAG FastAPI

A small FastAPI + Ollama project that answers questions from one local text document.

It exposes a simple HTTP endpoint, includes a terminal chat loop, and ships with a Bash script for running a fixed set of test questions.

## ✨ What it does

- reads one source document from `data/my_document.txt`
- builds an in-memory retrieval index
- retrieves supporting text for each question
- answers from that evidence or replies with `The document does not specify that.`

## 🧰 Stack

- Python
- FastAPI
- Uvicorn
- Ollama
- local embedding + chat models

## 📁 Repo layout

```text
RAG-FastAPI/
├── chat_api.py         # terminal chat loop
├── data/
│   └── my_document.txt # source document
├── endpoints.py        # API route
├── main.py             # FastAPI app
├── rag.py              # retrieval and answer pipeline
├── requirements.txt    # Python dependencies
├── run.sh              # local startup helper
└── test_queries.sh     # simple query test runner
```

Notes:

- `logs/` is created by `run.sh` when the app starts.
- `.venv/`, `logs/`, and cache files are local-only and should not be committed.

## 🚀 Setup

### 1. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Install Ollama

Make sure the `ollama` command is available in your shell.

### 3. Pull the models

The project defaults to:

- chat model: `tinyllama`
- embedding model: `nomic-embed-text`

You can pull them yourself:

```bash
ollama pull tinyllama
ollama pull nomic-embed-text
```

Or let `run.sh` pull them if they are missing.

## ⚙️ Environment variables

The project works without extra configuration, but these variables are supported:

```bash
export OLLAMA_CHAT_MODEL=tinyllama
export OLLAMA_EMBED_MODEL=nomic-embed-text
```

`rag.py` also reads a handful of `RAG_*` tuning variables for chunking and retrieval. The defaults are already set in code, so you only need them if you want to experiment locally.

## ▶️ Run the project

### Start the API and Ollama helper

```bash
./run.sh
```

This starts:

- `ollama serve` if it is not already running
- FastAPI on `http://127.0.0.1:8000`

### Open the docs

```text
http://127.0.0.1:8000/docs
```

### Query the API directly

```bash
curl -G --data-urlencode "query=What do polar bears eat?" \
  http://127.0.0.1:8000/query/
```

## 💬 Chat flow

Run the terminal chat loop:

```bash
python chat_api.py
```

Type `exit` or `quit` to stop.

## 🧪 Test questions

Run the bundled query script:

```bash
./test_queries.sh
```

If your API is on another host or port:

```bash
BASE_URL=http://127.0.0.1:9000 ./test_queries.sh
```

## 📄 Swap the source document

The current source file is:

```text
data/my_document.txt
```

To swap documents without changing code, replace the contents of that file with another plain-text document.

If you want to use a different filename, update `FILE_PATH` in `rag.py`.

## 🔑 Important files

- `rag.py`: retrieval, evidence filtering, abstention checks, and answer generation
- `endpoints.py`: `/query/` endpoint
- `chat_api.py`: local chat loop
- `run.sh`: local startup helper for Ollama and FastAPI
- `test_queries.sh`: fixed question runner for quick checks
- `data/my_document.txt`: the current document being indexed

## ⚠️ Current limitations

- indexes one local text document at a time
- expects plain text, not PDFs or scanned files
- answers are only as good as the source text and retrieved evidence
- exact values, exact regions, dates, species, and similar details will often return `The document does not specify that.` unless they are stated clearly in the document
- answer wording is grounded, but sometimes still more literal than polished
- `run.sh` is built for local Linux-style shells

## 🧭 Keep it portable

- keep the source document inside `data/`
- use relative paths in your own scripts and notes
- do not commit `.venv/`, `logs/`, `__pycache__/`, or local temp files
- prefer environment variables for model choices instead of editing code for each machine

## 🛠️ Troubleshooting

### `ollama: command not found`

Install Ollama and make sure it is in your `PATH`.

### API is down after `./run.sh`

Check:

```bash
tail -f logs/api.log
```

### Models are missing

Pull them manually:

```bash
ollama pull tinyllama
ollama pull nomic-embed-text
```

### `./test_queries.sh` says the server is not reachable

Start the API first:

```bash
./run.sh
```

### You changed `data/my_document.txt` but answers did not update

Restart the app or rerun a query after the file timestamp changes. The index is rebuilt when the document mtime changes.
