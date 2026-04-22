from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from jarvis.brain.chat import ChatService
from jarvis.brain.ollama import OllamaError
from jarvis.config import Config
from jarvis.core.app import build_app
from jarvis.core.types import ChatTurn
from jarvis.interface.api import create_app


class _StubOllama:
    def __init__(self, reply: str | None = None, raise_exc: Exception | None = None):
        self._reply = reply
        self._raise = raise_exc
        self.calls: list[dict] = []

    # intent-plan path (unused in chat tests but needed by IntelligenceLayer)
    async def generate_plan(self, text, allowed_actions):  # pragma: no cover
        return {"intent": "unknown", "steps": []}

    async def chat(self, *, system, history, user):
        self.calls.append({"system": system, "history": list(history), "user": user})
        if self._raise is not None:
            raise self._raise
        return self._reply


async def test_chat_service_returns_reply_and_updates_history():
    ollama = _StubOllama(reply="  Hi there.  ")
    chat = ChatService(ollama, window=3)
    reply = await chat.reply("hi")
    assert reply == "Hi there."
    history = chat.history
    assert [t.role for t in history] == ["user", "assistant"]
    assert history[0].content == "hi"
    assert history[1].content == "Hi there."


async def test_chat_service_passes_prior_history():
    ollama = _StubOllama(reply="ok")
    chat = ChatService(ollama, window=5)
    chat.seed_history(
        [
            ChatTurn(role="user", content="first"),
            ChatTurn(role="assistant", content="reply1"),
        ]
    )
    await chat.reply("second")
    call = ollama.calls[0]
    assert call["user"] == "second"
    assert call["history"] == [("user", "first"), ("assistant", "reply1")]


async def test_chat_service_returns_none_when_llm_errors():
    ollama = _StubOllama(raise_exc=OllamaError("down"))
    chat = ChatService(ollama, window=3)
    assert await chat.reply("hi") is None
    assert chat.history == []  # no exchange persisted on failure


async def test_chat_service_returns_none_on_empty_reply():
    ollama = _StubOllama(reply="   ")
    chat = ChatService(ollama, window=3)
    assert await chat.reply("hi") is None


async def test_chat_service_respects_window_bound():
    ollama = _StubOllama(reply="ok")
    chat = ChatService(ollama, window=2)  # keep 2 exchanges = 4 turns
    for i in range(5):
        await chat.reply(f"msg{i}")
    assert len(chat.history) == 4
    assert chat.history[0].content == "msg3"


@pytest.fixture
def client_with_chat(tmp_path: Path, monkeypatch):
    cfg = Config(
        data_dir=tmp_path / "memory",
        log_dir=tmp_path / "logs",
        use_ollama=True,
        enable_chat=True,
    )
    state = build_app(cfg)
    # Swap Ollama clients for a stub so no real network call is made.
    stub = _StubOllama(reply="Hello, how may I help?")
    state.chat.ollama = stub  # type: ignore[union-attr]
    state.brain.ollama = stub  # ensure intent parser stub returns unknown
    app = create_app(state)
    with TestClient(app) as c:
        yield c, state


def test_utterance_returns_chat_reply_when_intent_unknown(client_with_chat):
    client, _state = client_with_chat
    resp = client.post("/utterance", json={"text": "hi"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["intent"]["intent"] == "unknown"
    assert data["task"] is None
    assert data["reply"] == "Hello, how may I help?"


def test_utterance_ignores_chat_when_intent_is_actionable(client_with_chat):
    client, _state = client_with_chat
    resp = client.post("/utterance", json={"text": "echo hello"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["intent"]["intent"] == "single_step"
    assert data["task"]["status"] == "completed"
    assert data["reply"] is None


def test_chat_endpoint_returns_reply(client_with_chat):
    client, _state = client_with_chat
    resp = client.post("/chat", json={"text": "how are you"})
    assert resp.status_code == 200
    assert resp.json() == {"reply": "Hello, how may I help?"}


def test_chat_history_is_persisted(client_with_chat):
    client, _state = client_with_chat
    client.post("/utterance", json={"text": "hi"})
    history = client.get("/chat").json()
    assert [t["role"] for t in history] == ["user", "assistant"]
    assert history[0]["content"] == "hi"
    assert history[1]["content"] == "Hello, how may I help?"


def test_chat_clear_wipes_history(client_with_chat):
    client, state = client_with_chat
    client.post("/utterance", json={"text": "hi"})
    assert client.get("/chat").json()  # non-empty
    resp = client.delete("/chat")
    assert resp.status_code == 200 and resp.json() == {"cleared": True}
    assert client.get("/chat").json() == []
    assert state.chat.history == []


def test_chat_endpoint_503_when_disabled(tmp_path: Path):
    cfg = Config(
        data_dir=tmp_path / "memory",
        log_dir=tmp_path / "logs",
        use_ollama=False,
        enable_chat=False,
    )
    state = build_app(cfg)
    assert state.chat is None
    app = create_app(state)
    with TestClient(app) as c:
        resp = c.post("/chat", json={"text": "hi"})
    assert resp.status_code == 503
