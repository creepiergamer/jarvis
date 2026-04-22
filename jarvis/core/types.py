"""Shared data types.

All types are Pydantic models so they round-trip cleanly through the JSON
memory store and the FastAPI interface.
"""
from __future__ import annotations

import time
import uuid
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class PermissionTier(int, Enum):
    """Permission tiers gate command execution.

    LOW     – read-only or trivially reversible (open app, read file)
    MEDIUM  – write or mutate user state (write file, run known script)
    HIGH    – system-altering or destructive (delete, shutdown)
    """

    LOW = 0
    MEDIUM = 1
    HIGH = 2


class StepStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"
    AWAITING_CONFIRMATION = "awaiting_confirmation"


class TaskStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    AWAITING_CONFIRMATION = "awaiting_confirmation"


class Step(BaseModel):
    """Single unit of work executed by the command executor."""

    id: int
    action: str
    params: dict[str, Any] = Field(default_factory=dict)
    status: StepStatus = StepStatus.PENDING
    result: Any | None = None
    error: str | None = None
    attempts: int = 0


class Task(BaseModel):
    """Ordered collection of steps with resumable progress.

    A task is the unit of persistence: the engine saves it after every
    state change so execution can resume after a crash or restart.
    """

    task_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    goal: str
    steps: list[Step]
    current_step: int = 0
    status: TaskStatus = TaskStatus.PENDING
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)

    def touch(self) -> None:
        self.updated_at = time.time()


class ChatTurn(BaseModel):
    """A single turn of conversational chat (not executable)."""

    role: str  # "user" | "assistant"
    content: str
    ts: float = Field(default_factory=time.time)


class Conversation(BaseModel):
    """A multi-turn dialog with its own rolling history and pending state."""

    conversation_id: str = Field(default_factory=lambda: "c_" + uuid.uuid4().hex[:12])
    started_at: float = Field(default_factory=time.time)
    last_active_at: float = Field(default_factory=time.time)
    history: list[ChatTurn] = Field(default_factory=list)
    # If set, the agent asked a question on the previous turn and is
    # waiting for the user to answer before taking further action.
    pending_question: str | None = None
    user_name: str | None = None

    def touch(self) -> None:
        self.last_active_at = time.time()


class Episode(BaseModel):
    """One recorded interaction suitable for long-term recall.

    Stored under ``data/memory/episodes/<YYYY-MM-DD>.json`` so "yesterday"
    style queries can fetch a single file and scan it.
    """

    ts: float = Field(default_factory=time.time)
    date: str  # YYYY-MM-DD (local day of ``ts``)
    conversation_id: str
    user: str
    assistant: str
    action: dict[str, Any] | None = None
    summary: str | None = None


class Intent(BaseModel):
    """Structured output of the intelligence layer.

    ``intent`` is one of:
      - ``single_step`` – ``steps`` has exactly one entry
      - ``multi_step_task`` – ``steps`` has two or more entries
      - ``macro`` – ``target`` names a saved macro to expand
      - ``unknown`` – parser could not classify; do NOT execute
    """

    intent: str
    steps: list[Step] = Field(default_factory=list)
    target: str | None = None
    raw: str = ""
