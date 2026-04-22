"""JSON-backed persistent memory.

Three logical collections are kept on disk:

- ``tasks.json``        – active and recently-completed tasks
- ``history.json``      – log of executed intents / commands
- ``preferences.json``  – user preferences + saved macros

Reads and writes go through :class:`MemoryStore`, which serialises all
I/O behind an :class:`asyncio.Lock` and writes atomically via a temp
file + ``os.replace`` to prevent corruption on crash.
"""
from __future__ import annotations

import asyncio
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from jarvis.core.types import ChatTurn, Conversation, Task


class MemoryStore:
    """Async-safe JSON memory store."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._lock = asyncio.Lock()
        self._tasks_path = self.data_dir / "tasks.json"
        self._history_path = self.data_dir / "history.json"
        self._prefs_path = self.data_dir / "preferences.json"
        self._chat_path = self.data_dir / "chat.json"
        self._conv_path = self.data_dir / "conversations.json"

    # ------------------------------------------------------------------ tasks

    async def save_task(self, task: Task) -> None:
        async with self._lock:
            tasks = self._read_json(self._tasks_path, default={})
            tasks[task.task_id] = task.model_dump(mode="json")
            self._atomic_write(self._tasks_path, tasks)

    async def load_task(self, task_id: str) -> Task | None:
        async with self._lock:
            tasks = self._read_json(self._tasks_path, default={})
        data = tasks.get(task_id)
        return Task.model_validate(data) if data else None

    async def list_tasks(self) -> list[Task]:
        async with self._lock:
            tasks = self._read_json(self._tasks_path, default={})
        return [Task.model_validate(d) for d in tasks.values()]

    async def delete_task(self, task_id: str) -> bool:
        async with self._lock:
            tasks = self._read_json(self._tasks_path, default={})
            if task_id not in tasks:
                return False
            del tasks[task_id]
            self._atomic_write(self._tasks_path, tasks)
            return True

    # ---------------------------------------------------------------- history

    async def append_history(self, entry: dict[str, Any]) -> None:
        entry = {"ts": time.time(), **entry}
        async with self._lock:
            history = self._read_json(self._history_path, default=[])
            history.append(entry)
            # Bound the log so it can't grow unboundedly.
            if len(history) > 5000:
                history = history[-5000:]
            self._atomic_write(self._history_path, history)

    async def recent_history(self, limit: int = 50) -> list[dict[str, Any]]:
        async with self._lock:
            history = self._read_json(self._history_path, default=[])
        return history[-limit:]

    # ------------------------------------------------------------ preferences

    async def get_pref(self, key: str, default: Any = None) -> Any:
        async with self._lock:
            prefs = self._read_json(self._prefs_path, default={})
        return prefs.get(key, default)

    async def set_pref(self, key: str, value: Any) -> None:
        async with self._lock:
            prefs = self._read_json(self._prefs_path, default={})
            prefs[key] = value
            self._atomic_write(self._prefs_path, prefs)

    async def all_prefs(self) -> dict[str, Any]:
        async with self._lock:
            return self._read_json(self._prefs_path, default={})

    # --------------------------------------------------------------- chat log

    async def append_chat(self, turn: ChatTurn) -> None:
        """Append a single chat turn, keeping only the last 200."""
        async with self._lock:
            log = self._read_json(self._chat_path, default=[])
            log.append(turn.model_dump(mode="json"))
            if len(log) > 200:
                log = log[-200:]
            self._atomic_write(self._chat_path, log)

    async def recent_chat(self, limit: int = 20) -> list[ChatTurn]:
        async with self._lock:
            log = self._read_json(self._chat_path, default=[])
        tail = log[-limit:] if limit else log
        return [ChatTurn.model_validate(d) for d in tail]

    async def clear_chat(self) -> None:
        async with self._lock:
            self._atomic_write(self._chat_path, [])

    # ---------------------------------------------------------- conversations

    async def save_conversation(self, conv: Conversation) -> None:
        async with self._lock:
            convs = self._read_json(self._conv_path, default={})
            convs[conv.conversation_id] = conv.model_dump(mode="json")
            # Prune: keep the 200 most recent conversations.
            if len(convs) > 200:
                ordered = sorted(
                    convs.values(), key=lambda c: c.get("last_active_at", 0), reverse=True
                )
                convs = {c["conversation_id"]: c for c in ordered[:200]}
            self._atomic_write(self._conv_path, convs)

    async def load_conversation(self, conversation_id: str) -> Conversation | None:
        async with self._lock:
            convs = self._read_json(self._conv_path, default={})
        data = convs.get(conversation_id)
        return Conversation.model_validate(data) if data else None

    async def list_conversations(self, *, limit: int = 20) -> list[Conversation]:
        async with self._lock:
            convs = self._read_json(self._conv_path, default={})
        ordered = sorted(
            convs.values(), key=lambda c: c.get("last_active_at", 0), reverse=True
        )
        return [Conversation.model_validate(c) for c in ordered[:limit]]

    async def delete_conversation(self, conversation_id: str) -> bool:
        async with self._lock:
            convs = self._read_json(self._conv_path, default={})
            if conversation_id not in convs:
                return False
            del convs[conversation_id]
            self._atomic_write(self._conv_path, convs)
            return True

    # -------------------------------------------------------------- internals

    @staticmethod
    def _read_json(path: Path, default: Any) -> Any:
        if not path.exists():
            return default
        try:
            with path.open("r", encoding="utf-8") as f:
                return json.load(f)
        except json.JSONDecodeError:
            # Corrupt file: back it up and start fresh rather than crashing.
            backup = path.with_suffix(path.suffix + f".corrupt.{int(time.time())}")
            path.rename(backup)
            return default

    @staticmethod
    def _atomic_write(path: Path, data: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, sort_keys=True, default=str)
            os.replace(tmp_path, path)
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise
