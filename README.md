# Healthcare RAG Agent

[![CI](https://github.com/Aleesha-Ismail/healthcare-rag-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Aleesha-Ismail/healthcare-rag-agent/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A retrieval-augmented medical question-answering chatbot. It embeds the
[MedQuAD](https://github.com/abachaa/MedQuAD) question/answer corpus into Qdrant,
retrieves the closest passages for a user question, and asks a Groq-hosted
Llama model to answer **only from the retrieved context**.

> **Educational demo — not medical advice.** The answers are generated from a
> public dataset and can be incomplete or wrong. Always consult a qualified
> clinician for medical decisions.

## How it works

```mermaid
flowchart LR
    A[MedQuAD CSV] -->|all-MiniLM-L6-v2| B[(Qdrant collection)]
    U[User question] -->|embed| C[FastAPI /chat]
    C -->|top-k similarity search| B
    B -->|context passages| D{score >= MIN_SCORE?}
    D -->|no| E[Safe fallback answer]
    D -->|yes| F[Groq Llama 3.3 70B]
    F --> G[Answer + sources]
```

1. `upload_to_qdrant.py` reads the CSV, embeds each question/answer pair with
   `sentence-transformers/all-MiniLM-L6-v2`, and upserts it to Qdrant using
   deterministic IDs (re-runs update instead of duplicating).
2. `POST /chat` embeds the question, retrieves the top `TOP_K` passages, and
   drops anything below `MIN_SCORE`.
3. If nothing relevant is found, the API returns a fixed fallback message and
   never calls the LLM. Otherwise Groq generates an answer and the response
   includes the retrieved sources.

## Features

- FastAPI backend with a small static chat UI (no build step)
- Qdrant vector search with a similarity threshold
- **XSS-safe frontend** — answers and sources are rendered with `textContent`,
  never `innerHTML`
- Per-IP rate limiting (enabled by default)
- Optional shared-secret protection for `/chat` via `X-API-Key`
- Environment-based configuration, no secrets in the repo
- Mocked unit tests + GitHub Actions CI
- Docker image for deployment

## Quick start

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
```

Fill in the three required values:

| Variable | Where to get it |
| --- | --- |
| `qdrant_cluster_endpoint` | Qdrant Cloud dashboard, or `http://localhost:6333` |
| `qdrant_cluster_api_key` | Qdrant Cloud API key |
| `GROQ_API_KEY` | https://console.groq.com/keys |

### 3. Ingest the dataset

```bash
python upload_to_qdrant.py --recreate
```

Use `--recreate` the first time (or after changing the embedding model). Without
it, the script upserts over existing points with stable IDs.

### 4. Run

```bash
uvicorn app:app --reload
```

Open http://127.0.0.1:8000.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `qdrant_cluster_endpoint` | — (required) | Qdrant URL |
| `qdrant_cluster_api_key` | — (required) | Qdrant API key |
| `GROQ_API_KEY` | — (required) | Groq API key |
| `QDRANT_COLLECTION` | `medquad` | Collection name |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Generation model |
| `TOP_K` | `3` | Passages retrieved per question |
| `MIN_SCORE` | `0.35` | Minimum cosine similarity |
| `RATE_LIMIT_ENABLED` | `true` | Enable per-IP limiting |
| `RATE_LIMIT_MAX_REQUESTS` | `20` | Requests per window |
| `RATE_LIMIT_WINDOW_SECONDS` | `60` | Window length |
| `CHAT_API_KEY` | empty | If set, `/chat` requires `X-API-Key` |

## API

### `POST /chat`

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What are the symptoms of influenza?"}'
```

```json
{
  "answer": "Influenza typically causes fever, cough, sore throat, and fatigue.",
  "sources": [
    {
      "question": "What are the symptoms of influenza?",
      "focus_area": "Influenza",
      "source": "MedQuAD",
      "score": 0.82
    }
  ]
}
```

When no passage clears `MIN_SCORE`, the response is:

```json
{"answer": "I couldn't find that information in my medical database.", "sources": []}
```

### `GET /health`

```json
{"status": "ok", "collection": "medquad"}
```

### `GET /`

Serves the chat UI.

## Tests

The unit tests mock Qdrant, the embedding model, and the LLM, so they run
without Torch or API keys:

```bash
pip install -r requirements-test.txt
pytest -q
```

CI runs the same suite on every push and pull request.

## Docker

```bash
docker build -t healthcare-rag-agent .
docker run --env-file .env -p 8000:8000 healthcare-rag-agent
```

The image intentionally excludes `medquad.csv`; run the ingestion step
separately (locally or as a one-off job) because it writes to Qdrant, not the
container filesystem.

## Project structure

```text
app.py                 FastAPI app, retrieval, rate limiting, API routes
services.py            Lazy factories for Qdrant / embeddings / Groq
upload_to_qdrant.py    Dataset ingestion with deterministic point IDs
requirements.txt       Runtime dependencies (pinned)
requirements-test.txt  Lightweight test dependencies
tests/test_app.py      Mocked API tests
static/                Chat UI (HTML/CSS/JS)
templates/index.html   Jinja2 page
```

## Dataset

`medquad.csv` contains 60,049 medical question/answer pairs derived from
MedQuAD. It is committed (about 22 MB) so the project can be ingested offline.
If you fork this repo and want a smaller clone, move the CSV to Git LFS or a
release asset. Check the upstream dataset's terms before redistributing it.

## Limitations

- No conversation memory or user accounts.
- Retrieval quality depends on the embedding model and the dataset coverage.
- The fallback threshold reduces hallucination but does not eliminate it.
- Not a medical device and not suitable for clinical use.

## License

MIT — see [`LICENSE`](LICENSE).
