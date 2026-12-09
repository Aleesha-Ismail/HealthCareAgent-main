from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import app as app_module
import services


class FakeEmbedding:
    def encode(self, *args, **kwargs):
        return SimpleNamespace(tolist=lambda: [0.0, 0.0, 0.0])


class FakeQdrant:
    def __init__(self, score: float = 0.9):
        self.score = score
        self.calls = 0

    def query_points(self, **kwargs):
        self.calls += 1
        payload = {
            "question": "What is influenza?",
            "answer": "Influenza is a viral respiratory infection.",
            "source": "MedQuAD",
            "focus_area": "Influenza",
        }
        return SimpleNamespace(points=[SimpleNamespace(payload=payload, score=self.score)])


class FakeLLM:
    def __init__(self):
        self.prompts = []

    def invoke(self, messages):
        self.prompts.append(messages)
        return SimpleNamespace(content="Influenza is a viral infection.")


@pytest.fixture
def fake_qdrant():
    return FakeQdrant()


@pytest.fixture
def client(monkeypatch, fake_qdrant):
    monkeypatch.setenv("qdrant_cluster_endpoint", "http://localhost:6333")
    monkeypatch.setenv("qdrant_cluster_api_key", "test-key")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")

    monkeypatch.setattr(services, "create_qdrant", lambda: fake_qdrant)
    monkeypatch.setattr(services, "create_embedder", lambda: FakeEmbedding())
    monkeypatch.setattr(services, "create_llm", lambda: FakeLLM())
    monkeypatch.setattr(services, "build_message", lambda text: text)

    monkeypatch.setattr(app_module, "CHAT_API_KEY", "")
    monkeypatch.setattr(app_module, "RATE_LIMIT_ENABLED", False)
    app_module._rate_buckets.clear()

    with TestClient(app_module.app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_home_renders_chat_page(client):
    response = client.get("/")

    assert response.status_code == 200
    assert "Medical AI Chatbot" in response.text


def test_chat_returns_answer_and_sources(client):
    response = client.post("/chat", json={"message": "What is influenza?"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Influenza is a viral infection."
    assert body["sources"][0]["source"] == "MedQuAD"
    assert body["sources"][0]["score"] == 0.9


def test_chat_falls_back_when_similarity_is_low(client, fake_qdrant):
    fake_qdrant.score = 0.01

    response = client.post("/chat", json={"message": "unrelated question"})

    assert response.status_code == 200
    body = response.json()
    assert body["sources"] == []
    assert "couldn't find" in body["answer"]


def test_chat_rejects_empty_message(client):
    response = client.post("/chat", json={"message": ""})

    assert response.status_code == 422


def test_api_key_is_enforced_when_configured(client, monkeypatch):
    monkeypatch.setattr(app_module, "CHAT_API_KEY", "secret")

    assert client.post("/chat", json={"message": "hi"}).status_code == 401
    assert (
        client.post("/chat", json={"message": "hi"}, headers={"X-API-Key": "secret"}).status_code
        == 200
    )


def test_rate_limit_returns_429(client, monkeypatch):
    monkeypatch.setattr(app_module, "RATE_LIMIT_ENABLED", True)
    monkeypatch.setattr(app_module, "RATE_LIMIT_MAX_REQUESTS", 1)
    app_module._rate_buckets.clear()

    assert client.post("/chat", json={"message": "hi"}).status_code == 200
    assert client.post("/chat", json={"message": "hi"}).status_code == 429
