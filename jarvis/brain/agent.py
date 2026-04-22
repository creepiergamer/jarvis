"""Agentic conversation controller.

Extends the controlled-execution model from single-utterance dispatch
to a dialog-driven agent that can:

- reply conversationally,
- ask the user a clarifying question,
- propose + execute whitelisted actions,
- recall past interactions from the episodic memory.

Safety invariants the agent never violates:

1. Proposed actions are validated against the :class:`CommandRegistry`
   before execution.  Unknown / malformed action plans degrade to a
   plain reply apologising for the misunderstanding.
2. HIGH-tier steps still flow through the existing :class:`TaskEngine`
   confirmation pause — the agent does NOT bypass tier checks.
3. The LLM never sees a path, URL, or shell string that isn't already
   present in the conversation (we do not synthesise file paths for it).
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from jarvis.brain.ollama import OllamaClient, OllamaError
from jarvis.commands.registry import CommandRegistry
from jarvis.core.types import (
    ChatTurn,
    Conversation,
    Episode,
    Intent,
    Step,
    Task,
)
from jarvis.memory import EpisodeStore, MemoryStore
from jarvis.memory.episodes import today_str
from jarvis.tasks import TaskEngine

_log = logging.getLogger(__name__)


AGENT_SYSTEM_PROMPT = """You are JARVIS, a polite, concise personal AI assistant.

On every turn you MUST reply with a SINGLE JSON object and no other text.
The JSON MUST match exactly one of these shapes:

1. Small talk / explanations:
   {"move": "reply", "text": "<natural-language response>"}

2. Need more info before acting:
   {"move": "clarify", "text": "<a direct question to the user>"}

3. Execute one or more whitelisted actions NOW:
   {"move": "act",
    "preamble": "<what you're about to do, in natural language>",
    "steps": [{"action": "<allowed_action>", "params": {<required params>}}, ...]}

4. Ask for a memory lookup before answering:
   {"move": "recall", "question": "<what you want to look up>"}

Rules:
- Allowed actions and their required params are listed under "ALLOWED_ACTIONS"
  in the user message.  You MUST NOT propose any action that isn't listed.
- Prefer "act" when the request is clear and every required param is known.
- Prefer "clarify" when a required param is missing (e.g. user said
  "open the news" but didn't say which site).
- Prefer "recall" when the user asks about past conversations
  ("what did we do yesterday", "remember when I asked about X").
- Keep replies short and spoken-word-friendly.  Address the user by name
  when provided.
- Never claim to have done something unless you used "act" and the steps
  succeeded.
"""


@dataclass
class AgentTurn:
    """Outcome of one :meth:`Agent.step` call."""

    conversation_id: str
    move: str  # "reply" | "clarify" | "act" | "recall" | "error"
    reply: str | None = None
    clarifying_question: str | None = None
    task: Task | None = None
    action_steps: list[dict[str, Any]] = field(default_factory=list)
    recalled: list[Episode] = field(default_factory=list)


class Agent:
    """Stateful conversation agent backed by Ollama."""

    def __init__(
        self,
        *,
        ollama: OllamaClient,
        registry: CommandRegistry,
        engine: TaskEngine,
        store: MemoryStore,
        episodes: EpisodeStore,
        history_window: int = 10,
        recall_days: int = 30,
    ) -> None:
        self.ollama = ollama
        self.registry = registry
        self.engine = engine
        self.store = store
        self.episodes = episodes
        self.history_window = history_window
        self.recall_days = recall_days

    # ------------------------------------------------------------------- public

    async def step(self, conversation: Conversation, text: str) -> AgentTurn:
        """Advance one turn of ``conversation`` with the user's ``text``.

        The conversation object is mutated in-place (history appended,
        pending question consumed / set) and persisted via
        :class:`MemoryStore` before we return.
        """
        conversation.history.append(ChatTurn(role="user", content=text))
        conversation.touch()

        allowed = self._allowed_actions_summary()
        pending = conversation.pending_question
        # Consume the pending question — the user is answering it now.
        conversation.pending_question = None

        # Fire the LLM; on any structural failure we degrade gracefully.
        try:
            move = await self._call_llm(
                conversation, user_text=text, allowed=allowed, pending_hint=pending
            )
        except OllamaError as exc:
            _log.info("Agent LLM unavailable (%s); returning error turn", exc)
            reply = "I'm having trouble thinking right now — the local model is unreachable."
            conversation.history.append(ChatTurn(role="assistant", content=reply))
            await self._persist(conversation, user_text=text, assistant_text=reply, action=None)
            return AgentTurn(conversation_id=conversation.conversation_id, move="error", reply=reply)

        return await self._dispatch(conversation, user_text=text, move=move)

    # ---------------------------------------------------------------- internals

    def _allowed_actions_summary(self) -> list[dict[str, Any]]:
        return [
            {
                "name": spec.name,
                "permission": spec.permission.name,
                "required_params": list(spec.required_params),
                "description": spec.description,
            }
            for spec in self.registry.all()
        ]

    async def _call_llm(
        self,
        conversation: Conversation,
        *,
        user_text: str,
        allowed: list[dict[str, Any]],
        pending_hint: str | None,
        extra_context: str | None = None,
    ) -> dict[str, Any]:
        # Build a rolling history in (role, content) form for the LLM.
        window = conversation.history[-(self.history_window * 2) : -1]
        history_pairs = [(t.role, t.content) for t in window if t.role in {"user", "assistant"}]

        context_blocks = [f"ALLOWED_ACTIONS: {json.dumps(allowed)}"]
        if conversation.user_name:
            context_blocks.append(f"USER_NAME: {conversation.user_name}")
        if pending_hint:
            context_blocks.append(f"PENDING_QUESTION_YOU_ASKED: {pending_hint}")
        if extra_context:
            context_blocks.append(extra_context)
        context_blocks.append(f"USER: {user_text}")
        user_msg = "\n".join(context_blocks)

        return await self.ollama.chat_json(
            system=AGENT_SYSTEM_PROMPT,
            history=history_pairs,
            user=user_msg,
        )

    async def _dispatch(
        self, conversation: Conversation, *, user_text: str, move: dict[str, Any]
    ) -> AgentTurn:
        kind = move.get("move")
        if kind == "reply":
            return await self._do_reply(conversation, user_text, move)
        if kind == "clarify":
            return await self._do_clarify(conversation, user_text, move)
        if kind == "act":
            return await self._do_act(conversation, user_text, move)
        if kind == "recall":
            return await self._do_recall(conversation, user_text, move)
        # Unknown move → graceful fallback.
        fallback = "I didn't quite understand that — could you rephrase?"
        conversation.history.append(ChatTurn(role="assistant", content=fallback))
        await self._persist(conversation, user_text=user_text, assistant_text=fallback, action=None)
        return AgentTurn(
            conversation_id=conversation.conversation_id, move="error", reply=fallback
        )

    async def _do_reply(
        self, conversation: Conversation, user_text: str, move: dict[str, Any]
    ) -> AgentTurn:
        reply = str(move.get("text") or "").strip() or "..."
        conversation.history.append(ChatTurn(role="assistant", content=reply))
        await self._persist(conversation, user_text=user_text, assistant_text=reply, action=None)
        return AgentTurn(conversation_id=conversation.conversation_id, move="reply", reply=reply)

    async def _do_clarify(
        self, conversation: Conversation, user_text: str, move: dict[str, Any]
    ) -> AgentTurn:
        question = str(move.get("text") or "").strip()
        if not question:
            return await self._do_reply(
                conversation, user_text, {"text": "Could you say that a different way?"}
            )
        conversation.pending_question = question
        conversation.history.append(ChatTurn(role="assistant", content=question))
        await self._persist(conversation, user_text=user_text, assistant_text=question, action=None)
        return AgentTurn(
            conversation_id=conversation.conversation_id,
            move="clarify",
            reply=question,
            clarifying_question=question,
        )

    async def _do_act(
        self, conversation: Conversation, user_text: str, move: dict[str, Any]
    ) -> AgentTurn:
        raw_steps = move.get("steps") or []
        preamble = str(move.get("preamble") or "").strip()

        steps = self._validate_steps(raw_steps)
        if not steps:
            return await self._do_reply(
                conversation,
                user_text,
                {
                    "text": (
                        "I can't do that directly — the action I picked isn't in my "
                        "allowed set.  Could you rephrase, or give me an exact command "
                        "like 'open_url url=…'?"
                    )
                },
            )

        intent = Intent(intent="multi_step_task" if len(steps) > 1 else "single_step",
                        steps=steps, raw=user_text)
        task = await self.engine.create_from_intent(intent)
        task = await self.engine.run(task)

        # Build a human-readable rendering of the task outcome.
        assistant_text = preamble or "Done."
        if task.status.value != "completed":
            assistant_text += f" (Task ended with status: {task.status.value})"
        conversation.history.append(ChatTurn(role="assistant", content=assistant_text))
        await self._persist(
            conversation,
            user_text=user_text,
            assistant_text=assistant_text,
            action={
                "task_id": task.task_id,
                "status": task.status.value,
                "steps": [
                    {"action": s.action, "params": s.params, "status": s.status.value}
                    for s in task.steps
                ],
            },
        )
        return AgentTurn(
            conversation_id=conversation.conversation_id,
            move="act",
            reply=assistant_text,
            task=task,
            action_steps=[{"action": s.action, "params": s.params} for s in task.steps],
        )

    async def _do_recall(
        self, conversation: Conversation, user_text: str, move: dict[str, Any]
    ) -> AgentTurn:
        query = str(move.get("question") or user_text).strip()
        recalled = await self.episodes.search(query, days=self.recall_days, limit=5)

        if not recalled:
            text = "I don't recall anything matching that from our past conversations."
            conversation.history.append(ChatTurn(role="assistant", content=text))
            await self._persist(
                conversation, user_text=user_text, assistant_text=text, action=None
            )
            return AgentTurn(
                conversation_id=conversation.conversation_id,
                move="recall",
                reply=text,
                recalled=[],
            )

        # Ask the LLM to phrase an answer grounded in the recalled episodes.
        summary = "\n".join(
            f"- [{ep.date}] user said {ep.user!r}; "
            f"assistant said {ep.assistant!r}"
            + (f"; action: {ep.action}" if ep.action else "")
            for ep in recalled
        )
        extra = f"RECALLED_EPISODES:\n{summary}"
        try:
            followup = await self._call_llm(
                conversation,
                user_text=user_text,
                allowed=self._allowed_actions_summary(),
                pending_hint=None,
                extra_context=extra,
            )
        except OllamaError:
            followup = {"move": "reply", "text": summary}

        # Force the follow-up to be a plain reply — no further recall loops.
        if followup.get("move") != "reply":
            followup = {
                "move": "reply",
                "text": str(followup.get("text") or summary),
            }
        turn = await self._do_reply(conversation, user_text, followup)
        turn.move = "recall"
        turn.recalled = list(recalled)
        return turn

    def _validate_steps(self, raw_steps: Any) -> list[Step]:
        if not isinstance(raw_steps, list) or not raw_steps:
            return []
        steps: list[Step] = []
        for idx, raw in enumerate(raw_steps, start=1):
            if not isinstance(raw, dict):
                return []
            action = raw.get("action")
            params = raw.get("params") or {}
            if not isinstance(action, str) or not isinstance(params, dict):
                return []
            if not self.registry.has(action):
                return []
            if self.registry.validate(action, params):
                return []
            steps.append(Step(id=idx, action=action, params=params))
        return steps

    async def _persist(
        self,
        conversation: Conversation,
        *,
        user_text: str,
        assistant_text: str,
        action: dict[str, Any] | None,
    ) -> None:
        await self.store.save_conversation(conversation)
        await self.episodes.append(
            Episode(
                date=today_str(),
                conversation_id=conversation.conversation_id,
                user=user_text,
                assistant=assistant_text,
                action=action,
            )
        )


def today() -> str:
    """Expose today's date for callers that want to log with the same key."""
    return date.today().strftime("%Y-%m-%d")
