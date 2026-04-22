"""Thin async client for an Ollama-compatible LLM runtime.

We keep this module dependency-light: only ``httpx`` is used at runtime.
If Ollama is not reachable the caller catches the exception and falls
back to the deterministic parser.
"""
from __future__ import annotations

import json
import logging
from typing import Any

import httpx

_log = logging.getLogger(__name__)


SYSTEM_PROMPT = """You convert a user's natural-language request into a strict JSON command plan for a controlled execution system.

Rules:
- Output ONLY valid JSON matching the schema below. No prose, no markdown.
- Every step.action MUST be one of the allowed actions.
- If the request is unsafe, ambiguous, or not supported, return {"intent":"unknown","steps":[]}.

Schema:
{
  "intent": "single_step" | "multi_step_task" | "unknown",
  "steps": [
    { "id": <int>, "action": <string>, "params": { ... } }
  ]
}
"""


class OllamaError(RuntimeError):
    """Raised when the Ollama runtime is unreachable or returns garbage."""


class OllamaClient:
    """Async wrapper over the Ollama ``/api/generate`` endpoint."""

    def __init__(self, base_url: str, model: str, timeout_s: float) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s

    async def generate_plan(self, user_text: str, allowed_actions: list[str]) -> dict[str, Any]:
        """Ask the LLM to emit a JSON plan.  Raises :class:`OllamaError` on failure."""
        prompt = (
            f"Allowed actions: {', '.join(allowed_actions)}\n"
            f"User request: {user_text}\n"
            "JSON plan:"
        )
        payload = {
            "model": self.model,
            "prompt": prompt,
            "system": SYSTEM_PROMPT,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.0},
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                resp = await client.post(f"{self.base_url}/api/generate", json=payload)
                resp.raise_for_status()
                body = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise OllamaError(f"Ollama request failed: {exc}") from exc

        raw = body.get("response", "")
        if not raw:
            raise OllamaError("Ollama returned an empty response")

        try:
            plan = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise OllamaError(f"Ollama response was not JSON: {raw!r}") from exc

        if not isinstance(plan, dict) or "intent" not in plan:
            raise OllamaError(f"Ollama response missing 'intent': {plan!r}")
        plan.setdefault("steps", [])
        return plan

    async def chat(
        self,
        *,
        system: str,
        history: list[tuple[str, str]],
        user: str,
    ) -> str:
        """Generate a free-form natural-language reply (no JSON schema).

        ``history`` is a list of ``(role, content)`` tuples where role is
        ``"user"`` or ``"assistant"``.  Raises :class:`OllamaError` on
        transport / decode failure; otherwise returns the plain-text
        response.
        """
        messages = [{"role": "system", "content": system}]
        for role, content in history:
            if role not in {"user", "assistant"} or not content:
                continue
            messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": user})
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0.7},
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                resp = await client.post(f"{self.base_url}/api/chat", json=payload)
                resp.raise_for_status()
                body = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise OllamaError(f"Ollama chat request failed: {exc}") from exc
        message = body.get("message") or {}
        content = message.get("content", "")
        if not isinstance(content, str):
            raise OllamaError(f"Ollama chat returned non-string content: {content!r}")
        return content

    async def chat_json(
        self,
        *,
        system: str,
        history: list[tuple[str, str]],
        user: str,
    ) -> dict[str, Any]:
        """Chat with forced JSON output.  Raises :class:`OllamaError` on failure."""
        messages = [{"role": "system", "content": system}]
        for role, content in history:
            if role not in {"user", "assistant"} or not content:
                continue
            messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": user})
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.0},
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                resp = await client.post(f"{self.base_url}/api/chat", json=payload)
                resp.raise_for_status()
                body = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise OllamaError(f"Ollama chat_json request failed: {exc}") from exc
        message = body.get("message") or {}
        content = message.get("content", "")
        if not isinstance(content, str) or not content.strip():
            raise OllamaError(f"Ollama chat_json empty content: {content!r}")
        try:
            data = json.loads(content)
        except json.JSONDecodeError as exc:
            raise OllamaError(f"Ollama chat_json non-JSON content: {content!r}") from exc
        if not isinstance(data, dict):
            raise OllamaError(f"Ollama chat_json did not return an object: {data!r}")
        return data

    async def health(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                resp = await client.get(f"{self.base_url}/api/tags")
                return resp.status_code == 200
        except httpx.HTTPError as exc:
            _log.debug("Ollama health check failed: %s", exc)
            return False
