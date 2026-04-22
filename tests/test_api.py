from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from jarvis.config import Config
from jarvis.core.app import build_app
from jarvis.interface.api import create_app


@pytest.fixture
def client(tmp_path: Path):
    cfg = Config(
        data_dir=tmp_path / "memory",
        log_dir=tmp_path / "logs",
        use_ollama=False,
    )
    state = build_app(cfg)
    app = create_app(state)
    with TestClient(app) as c:
        yield c


def test_health_lists_commands(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "echo" in data["commands"]


def test_utterance_runs_task(client):
    resp = client.post("/utterance", json={"text": "echo hello"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["intent"]["intent"] == "single_step"
    assert data["task"]["status"] == "completed"
    assert data["task"]["steps"][0]["result"] == "hello"


def test_utterance_unknown_returns_no_task(client):
    resp = client.post("/utterance", json={"text": "please reformat the galaxy"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["intent"]["intent"] == "unknown"
    assert data["task"] is None


def test_task_not_found(client):
    resp = client.get("/tasks/does_not_exist")
    assert resp.status_code == 404
