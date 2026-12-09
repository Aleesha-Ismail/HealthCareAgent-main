"""Lazy factories for the heavy runtime dependencies.

Keeping imports inside the factory functions means the FastAPI module (and the
unit-test suite) can be imported without installing Torch, Transformers, or
Qdrant.
"""

import os

from dotenv import load_dotenv

load_dotenv()


def require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(
            f"Missing required environment variable: {name}. "
            "Copy .env.example to .env and fill it in."
        )
    return value


def create_qdrant():
    from qdrant_client import QdrantClient

    return QdrantClient(
        url=require_env("qdrant_cluster_endpoint"),
        api_key=require_env("qdrant_cluster_api_key"),
    )


def create_embedder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    )


def create_llm():
    from langchain_groq import ChatGroq

    return ChatGroq(
        model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        temperature=0.2,
        api_key=require_env("GROQ_API_KEY"),
    )


def build_message(text: str):
    from langchain_core.messages import HumanMessage

    return HumanMessage(content=text)
