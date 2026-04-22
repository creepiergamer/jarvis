"""FastAPI front-end.

Endpoints are intentionally minimal — they mirror the operations on
:class:`JarvisApp` so the HTTP surface has no extra logic of its own.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from jarvis.core.app import JarvisApp, build_app
from jarvis.core.types import ChatTurn, Task
from jarvis.scheduler import ScheduledJob


class UtteranceIn(BaseModel):
    text: str = Field(..., min_length=1)
    confirmed: bool = False


class AgentTurnIn(BaseModel):
    text: str = Field(..., min_length=1)
    conversation_id: str | None = None
    user_name: str | None = None


class ConfirmIn(BaseModel):
    confirmed: bool = True


class ScheduleIn(BaseModel):
    task_id: str
    execute_at: float
    repeat: str = "once"


def create_app(app_state: JarvisApp | None = None) -> FastAPI:
    state = app_state or build_app()

    @asynccontextmanager
    async def lifespan(_fastapi: FastAPI):
        await state.scheduler.start()
        try:
            yield
        finally:
            await state.scheduler.stop()

    fastapi_app = FastAPI(title="JARVIS", version="0.1.0", lifespan=lifespan)
    fastapi_app.state.jarvis = state

    @fastapi_app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "commands": state.registry.names()}

    @fastapi_app.get("/commands")
    async def list_commands() -> list[dict[str, Any]]:
        return [
            {
                "name": c.name,
                "permission": c.permission.name,
                "required_params": list(c.required_params),
                "description": c.description,
            }
            for c in state.registry.all()
        ]

    @fastapi_app.post("/utterance")
    async def handle_utterance(body: UtteranceIn) -> dict[str, Any]:
        result = await state.handle_utterance(body.text, confirmed=body.confirmed)
        return {
            "intent": result.intent.model_dump(mode="json"),
            "task": result.task.model_dump(mode="json") if result.task else None,
            "reply": result.reply,
        }

    @fastapi_app.post("/agent")
    async def agent_turn(body: AgentTurnIn) -> dict[str, Any]:
        """Run one multi-turn agent step (reply / clarify / act / recall)."""
        if state.agent is None:
            raise HTTPException(status_code=503, detail="agent disabled")
        result = await state.handle_agent_turn(
            body.text,
            conversation_id=body.conversation_id,
            user_name=body.user_name,
        )
        turn = result.agent_turn
        return {
            "conversation_id": result.conversation_id,
            "move": turn.move if turn else None,
            "reply": result.reply,
            "clarifying_question": turn.clarifying_question if turn else None,
            "task": result.task.model_dump(mode="json") if result.task else None,
            "recalled": [e.model_dump(mode="json") for e in (turn.recalled if turn else [])],
        }

    @fastapi_app.get("/conversations")
    async def list_conversations(limit: int = 20) -> list[dict[str, Any]]:
        convs = await state.store.list_conversations(limit=limit)
        return [c.model_dump(mode="json") for c in convs]

    @fastapi_app.get("/conversations/{conversation_id}")
    async def get_conversation(conversation_id: str) -> dict[str, Any]:
        conv = await state.store.load_conversation(conversation_id)
        if conv is None:
            raise HTTPException(status_code=404, detail="conversation not found")
        return conv.model_dump(mode="json")

    @fastapi_app.delete("/conversations/{conversation_id}")
    async def delete_conversation(conversation_id: str) -> dict[str, Any]:
        ok = await state.store.delete_conversation(conversation_id)
        if not ok:
            raise HTTPException(status_code=404, detail="conversation not found")
        return {"conversation_id": conversation_id, "deleted": True}

    @fastapi_app.get("/episodes")
    async def list_episodes(
        day: str | None = None,
        start: str | None = None,
        end: str | None = None,
        days: int = 7,
        q: str | None = None,
    ) -> list[dict[str, Any]]:
        if q:
            eps = await state.episodes.search(q, days=days)
        elif day:
            eps = await state.episodes.get_day(day)
        elif start and end:
            eps = await state.episodes.get_range(start, end)
        else:
            eps = await state.episodes.recent(days=days)
        return [e.model_dump(mode="json") for e in eps]

    @fastapi_app.post("/chat")
    async def chat(body: UtteranceIn) -> dict[str, Any]:
        """Pure conversational endpoint — never triggers command execution."""
        if state.chat is None:
            raise HTTPException(status_code=503, detail="chat disabled")
        reply = await state.chat.reply(body.text)
        if reply is None:
            raise HTTPException(status_code=502, detail="chat LLM unavailable")
        await state.store.append_chat(ChatTurn(role="user", content=body.text))
        await state.store.append_chat(ChatTurn(role="assistant", content=reply))
        return {"reply": reply}

    @fastapi_app.get("/chat")
    async def chat_history(limit: int = 20) -> list[dict[str, Any]]:
        turns = await state.store.recent_chat(limit=limit)
        return [t.model_dump(mode="json") for t in turns]

    @fastapi_app.delete("/chat")
    async def chat_clear() -> dict[str, Any]:
        await state.store.clear_chat()
        if state.chat is not None:
            state.chat.seed_history([])
        return {"cleared": True}

    @fastapi_app.get("/tasks")
    async def list_tasks() -> list[dict[str, Any]]:
        tasks = await state.store.list_tasks()
        return [t.model_dump(mode="json") for t in tasks]

    @fastapi_app.get("/tasks/{task_id}")
    async def get_task(task_id: str) -> dict[str, Any]:
        task = await state.store.load_task(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="task not found")
        return task.model_dump(mode="json")

    @fastapi_app.post("/tasks/{task_id}/resume")
    async def resume_task(task_id: str, body: ConfirmIn) -> dict[str, Any]:
        task: Task | None = await state.engine.resume(task_id, confirmed=body.confirmed)
        if task is None:
            raise HTTPException(status_code=404, detail="task not found")
        return task.model_dump(mode="json")

    @fastapi_app.post("/tasks/{task_id}/cancel")
    async def cancel_task(task_id: str) -> dict[str, Any]:
        task = await state.engine.cancel(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="task not found")
        return task.model_dump(mode="json")

    @fastapi_app.get("/history")
    async def history(limit: int = 50) -> list[dict[str, Any]]:
        return await state.store.recent_history(limit=limit)

    @fastapi_app.post("/schedule")
    async def schedule(body: ScheduleIn) -> dict[str, Any]:
        if body.repeat not in {"once", "hourly", "daily", "weekly"}:
            raise HTTPException(status_code=400, detail="invalid repeat value")
        task = await state.store.load_task(body.task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="task not found")
        job = ScheduledJob(
            task_id=body.task_id, execute_at=body.execute_at, repeat=body.repeat  # type: ignore[arg-type]
        )
        state.scheduler.schedule(job)
        return {"job_id": job.job_id, "execute_at": job.execute_at, "repeat": job.repeat}

    @fastapi_app.get("/schedule")
    async def list_schedule() -> list[dict[str, Any]]:
        return [
            {
                "job_id": j.job_id,
                "task_id": j.task_id,
                "execute_at": j.execute_at,
                "repeat": j.repeat,
                "last_run_at": j.last_run_at,
            }
            for j in state.scheduler.list_jobs()
        ]

    @fastapi_app.delete("/schedule/{job_id}")
    async def delete_schedule(job_id: str) -> dict[str, Any]:
        ok = state.scheduler.cancel(job_id)
        if not ok:
            raise HTTPException(status_code=404, detail="job not found")
        return {"job_id": job_id, "cancelled": True}

    return fastapi_app
