"""API and web UI integration tests using dependency-injected fake RAG chains."""

from typing import Any, Dict, List

from fastapi.testclient import TestClient
from langchain_core.documents import Document

from pdf_bot.config import Settings
from pdf_bot.core import create_app
from pdf_bot.helpers.chat import RAGService


class FakeQAChain:
    """Deterministic in-memory QA chain for fast, offline API tests."""

    def __init__(self, answer: str = "AI is artificial intelligence.", raise_error: bool = False):
        self.answer = answer
        self.raise_error = raise_error
        self.calls: List[str] = []

    def invoke(self, query: str) -> Dict[str, Any]:
        self.calls.append(query)
        if self.raise_error:
            raise RuntimeError("Internal connection details: secret://ollama-host")
        return {
            "result": self.answer,
            "source_documents": [
                Document(
                    page_content="Sample chunk.",
                    metadata={"source": "example.pdf", "page": 0},
                )
            ],
        }


def _make_client(
    chain: FakeQAChain | None = None,
    answer: str | None = None,
    **setting_overrides,
) -> tuple[TestClient, FakeQAChain]:
    fake_chain = chain or FakeQAChain(answer=answer or "AI is artificial intelligence.")
    settings = Settings(**setting_overrides)
    service = RAGService(qa_chain=fake_chain, settings=settings, chunk_count=12)
    app = create_app(rag_service=service, settings=settings)
    return TestClient(app), fake_chain


def test_homepage_loads():
    client, _ = _make_client()
    response = client.get("/")
    assert response.status_code == 200
    assert "RAG Chat Assistant" in response.text
    assert 'href="/static/styles.css"' in response.text


def test_health_endpoint():
    client, _ = _make_client()
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["indexed_chunks"] == 12
    assert "cache" in data


def test_empty_query_post():
    client, _ = _make_client()
    response = client.post("/", data={"query": "   "})
    assert response.status_code == 400
    assert "Query cannot be empty" in response.text


def test_too_long_query_post():
    client, _ = _make_client(max_input_length=50)
    response = client.post("/", data={"query": "a" * 51})
    assert response.status_code == 400
    assert "Query too long" in response.text


def test_valid_query_post_and_caching():
    client, chain = _make_client()

    first = client.post("/", data={"query": "What is AI?"})
    assert first.status_code == 200
    assert "AI is artificial intelligence." in first.text
    assert "example.pdf (page 1)" in first.text
    assert len(chain.calls) == 1

    # Normalized repeat query should hit LRU cache instead of invoking the chain again
    second = client.post("/", data={"query": "  what is ai?  "})
    assert second.status_code == 200
    assert "cached" in second.text
    assert len(chain.calls) == 1


def test_natural_language_not_corrupted_and_xss_escaped_once():
    client, chain = _make_client(answer="Use cross-validation to select a model.")

    # Natural English words like "select" / "drop" and apostrophes must not be mangled
    resp = client.post("/", data={"query": "What's the best way to select or drop features?"})
    assert resp.status_code == 200
    assert chain.calls[0] == "What's the best way to select or drop features?"
    assert "[filtered]" not in resp.text
    assert "&amp;#x27;" not in resp.text

    # XSS payloads must be escaped cleanly by Jinja2 (not executed and not double-escaped)
    xss_resp = client.post("/", data={"query": "<script>alert('XSS')</script>"})
    assert xss_resp.status_code == 200
    assert "<script>alert" not in xss_resp.text
    assert "&lt;script&gt;" in xss_resp.text
    assert "&amp;lt;script&amp;gt;" not in xss_resp.text


def test_json_debug_mode_and_session_isolation():
    fake_chain = FakeQAChain(answer="Grounded answer.")
    settings = Settings()
    service = RAGService(qa_chain=fake_chain, settings=settings, chunk_count=5)
    app = create_app(rag_service=service, settings=settings)

    client_a = TestClient(app)
    client_b = TestClient(app)

    resp_a = client_a.post("/?json=true", data={"query": "Session A question"})
    assert resp_a.status_code == 200
    payload_a = resp_a.json()
    assert len(payload_a["chat_history"]) == 1
    assert payload_a["chat_history"][0]["user"] == "Session A question"

    # A separate session must not see Session A's history
    resp_b = client_b.get("/?json=true")
    assert resp_b.status_code == 200
    assert resp_b.json()["chat_history"] == []

    # Clearing Session A wipes only Session A
    clear_resp = client_a.post("/clear", follow_redirects=False)
    assert clear_resp.status_code == 303
    after_clear = client_a.get("/?json=true")
    assert after_clear.json()["chat_history"] == []


def test_rest_api_chat_endpoint():
    client, chain = _make_client(answer="RRF merges dense and BM25 rankings.")

    resp = client.post("/api/chat", json={"query": "How does RRF work?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "RRF merges dense and BM25 rankings."
    assert body["sources"] == ["example.pdf (page 1)"]
    assert body["cached"] is False
    assert len(chain.calls) == 1

    cached_resp = client.post("/api/chat", json={"query": "how does rrf work?"})
    assert cached_resp.status_code == 200
    assert cached_resp.json()["cached"] is True
    assert len(chain.calls) == 1


def test_rest_api_handles_validation_and_backend_errors_safely():
    client, _ = _make_client(chain=FakeQAChain(raise_error=True))

    bad_req = client.post("/api/chat", json={"query": "   "})
    assert bad_req.status_code == 400

    err_resp = client.post("/api/chat", json={"query": "Trigger backend error"})
    assert err_resp.status_code == 503
    # Internal exception details must not leak to API callers
    assert "secret://ollama-host" not in err_resp.text