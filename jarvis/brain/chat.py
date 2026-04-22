"""Conversational chat layer.

Separate from the intent parser: this path is used *only* when the
intelligence layer classifies an utterance as ``unknown`` (i.e. there is
no whitelisted action to take).  It generates a plain-text response so
JARVIS can hold a conversation without bypassing the safety model — the
reply never triggers command execution.

History is a short rolling window kept in memory; it can optionally be
persisted via :meth:`MemoryStore.append_chat` so a new process picks up
where the previous one left off.
"""
from __future__ import annotations

import logging
from collections import deque

from jarvis.brain.ollama import OllamaClient, OllamaError
from jarvis.core.types import ChatTurn

_log = logging.getLogger(__name__)


DEFAULT_SYSTEM_PROMPT = (
    "You are JARVIS, a concise, polite personal assistant. "
    "You answer in natural language. "
    "You never claim to have taken an action — you only give information or chat. "
    "If the user asks for something that requires a system action "
    "(opening an app, running a script, reading a file), remind them to "
    "phrase it as a direct command (e.g. 'open notepad', 'echo hello', "
    "'read file C:\\\\path'). Keep replies short unless asked."
)


class ChatService:
    """Stateless-ish chat wrapper around an :class:`OllamaClient`.

    The service owns a rolling in-memory history of the last ``window``
    turns.  Each :meth:`reply` call appends the new exchange and returns
    the assistant's text.
    """

    def __init__(
        self,
        ollama: OllamaClient,
        *,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        window: int = 10,
    ) -> None:
        self.ollama = ollama
        self.system_prompt = system_prompt
        self._history: deque[ChatTurn] = deque(maxlen=max(2, window * 2))

    @property
    def history(self) -> list[ChatTurn]:
        return list(self._history)

    def seed_history(self, turns: list[ChatTurn]) -> None:
        """Replace in-memory history (e.g. reloaded from disk)."""
        self._history.clear()
        for turn in turns[-self._history.maxlen :] if self._history.maxlen else turns:
            self._history.append(turn)

    async def reply(self, user_text: str) -> str | None:
        """Generate a natural-language reply.

        Returns ``None`` if the LLM is unreachable or produces an empty
        response — the caller is expected to degrade gracefully (e.g.
        keep the existing "No executable steps" message).
        """
        try:
            text = await self.ollama.chat(
                system=self.system_prompt,
                history=[(t.role, t.content) for t in self._history],
                user=user_text,
            )
        except OllamaError as exc:
            _log.info("Chat LLM unavailable (%s); skipping reply", exc)
            return None
        text = (text or "").strip()
        if not text:
            return None
        self._history.append(ChatTurn(role="user", content=user_text))
        self._history.append(ChatTurn(role="assistant", content=text))
        return text
