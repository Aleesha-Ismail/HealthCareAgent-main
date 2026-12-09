import os
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from threading import Lock
from time import monotonic

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

import services

load_dotenv()

COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "medquad")
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.35"))
TOP_K = int(os.getenv("TOP_K", "3"))

CHAT_API_KEY = os.getenv("CHAT_API_KEY", "")
RATE_LIMIT_ENABLED = os.getenv("RATE_LIMIT_ENABLED", "true").lower() in {"1", "true", "yes"}
RATE_LIMIT_MAX_REQUESTS = int(os.getenv("RATE_LIMIT_MAX_REQUESTS", "20"))
RATE_LIMIT_WINDOW_SECONDS = int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "60"))

FALLBACK_ANSWER = "I couldn't find that information in my medical database."

_rate_buckets: dict[str, deque[float]] = defaultdict(deque)
_rate_lock = Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Create the expensive clients once, when the server starts."""
    app.state.qdrant = services.create_qdrant()
    app.state.embedding_model = services.create_embedder()
    app.state.llm = services.create_llm()
    yield


app = FastAPI(
    title="Medical RAG Chatbot",
    description="Retrieval-augmented medical Q&A over MedQuAD using Qdrant and Groq.",
    version="1.1.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)


def _client_host(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def _check_rate_limit(request: Request) -> None:
    """Small in-process sliding-window limiter (per client IP)."""
    if not RATE_LIMIT_ENABLED:
        return

    now = monotonic()
    host = _client_host(request)

    with _rate_lock:
        bucket = _rate_buckets[host]
        while bucket and now - bucket[0] > RATE_LIMIT_WINDOW_SECONDS:
            bucket.popleft()

        if len(bucket) >= RATE_LIMIT_MAX_REQUESTS:
            raise HTTPException(
                status_code=429,
                detail="Too many requests. Please wait a moment and try again.",
            )

        bucket.append(now)


def _check_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    """Optional shared-secret gate; disabled when CHAT_API_KEY is empty."""
    if CHAT_API_KEY and x_api_key != CHAT_API_KEY:
        raise HTTPException(status_code=401, detail="Missing or invalid API key.")


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/health")
async def health():
    return {"status": "ok", "collection": COLLECTION_NAME}


def retrieve(state, query: str, k: int = TOP_K):
    vector = state.embedding_model.encode(query, normalize_embeddings=True).tolist()

    results = state.qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=vector,
        limit=k,
    )

    # Drop weak matches so the LLM is not asked to answer from noise.
    return [point for point in results.points if point.score >= MIN_SCORE]


def build_context(points) -> str:
    chunks = []

    for point in points:
        payload = point.payload or {}
        chunks.append(
            f"""Question:
{payload.get('question', '')}

Answer:
{payload.get('answer', '')}

Source:
{payload.get('source', '')}

Disease:
{payload.get('focus_area', '')}

--------------------"""
        )

    return "\n\n".join(chunks)


@app.post("/chat")
async def chat(
    payload: ChatRequest,
    request: Request,
    _: None = Depends(_check_api_key),
):
    _check_rate_limit(request)

    docs = retrieve(request.app.state, payload.message)

    if not docs:
        return {"answer": FALLBACK_ANSWER, "sources": []}

    prompt = f"""
You are a careful medical information assistant.

Answer ONLY using the provided context.
If the context does not contain the answer, reply exactly with:

"{FALLBACK_ANSWER}"

Do not invent facts, dosages, or diagnoses.

Context:

{build_context(docs)}

Question:

{payload.message}
"""

    response = request.app.state.llm.invoke(services.build_message(prompt))

    return {
        "answer": response.content,
        "sources": [
            {
                "question": (point.payload or {}).get("question", ""),
                "focus_area": (point.payload or {}).get("focus_area", ""),
                "source": (point.payload or {}).get("source", ""),
                "score": point.score,
            }
            for point in docs
        ],
    }
