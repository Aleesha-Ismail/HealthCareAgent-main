import os

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage


load_dotenv()

COLLECTION_NAME = "medquad"

app = FastAPI(title="Medical RAG Chatbot")


app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")


client = QdrantClient(
    url=os.getenv("qdrant_cluster_endpoint"),
    api_key=os.getenv("qdrant_cluster_api_key"),
)

embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.2,
    api_key=os.getenv("GROQ_API_KEY"),
)


class ChatRequest(BaseModel):
    message: str


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {"request": request},
    )


def retrieve(query, k=3):

    vector = embedding_model.encode(
        query,
        normalize_embeddings=True
    ).tolist()

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=vector,
        limit=k,
    )

    return results.points


def build_context(points):

    context = ""

    for p in points:

        payload = p.payload

        context += f"""
Question:
{payload['question']}

Answer:
{payload['answer']}

Source:
{payload['source']}

Disease:
{payload['focus_area']}

--------------------
"""

    return context


@app.post("/chat")
async def chat(request: ChatRequest):

    docs = retrieve(request.message)

    context = build_context(docs)

    prompt = f"""
You are a medical assistant.

Answer ONLY using the provided context.

If the answer is unavailable, say:

"I couldn't find that information in my medical database."

Context:

{context}

Question:

{request.message}
"""

    response = llm.invoke(
        [HumanMessage(content=prompt)]
    )

    return {
        "answer": response.content,
        "sources": [
            {
                "question": d.payload["question"],
                "focus_area": d.payload["focus_area"],
                "source": d.payload["source"],
                "score": d.score,
            }
            for d in docs
        ],
    }