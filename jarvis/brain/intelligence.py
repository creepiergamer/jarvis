"""Intelligence layer: natural language → structured :class:`Intent`.

The layer tries an LLM first (if enabled and reachable) and falls back
to the deterministic rule-based parser.  Both paths validate the result
against the command registry so the rest of the system never sees an
action it can't execute.
"""
from __future__ import annotations

import logging
from typing import Any

from jarvis.brain.ollama import OllamaClient, OllamaError
from jarvis.brain.parser import RuleBasedParser
from jarvis.commands.registry import CommandRegistry
from jarvis.core.types import Intent, Step

_log = logging.getLogger(__name__)


class IntelligenceLayer:
    def __init__(
        self,
        registry: CommandRegistry,
        parser: RuleBasedParser,
        ollama: OllamaClient | None = None,
    ) -> None:
        self.registry = registry
        self.parser = parser
        self.ollama = ollama

    async def interpret(self, text: str) -> Intent:
        text = (text or "").strip()
        if not text:
            return Intent(intent="unknown", raw=text)

        if self.ollama is not None:
            try:
                raw_plan = await self.ollama.generate_plan(text, self.registry.names())
                intent = self._validate_plan(raw_plan, text)
                if intent.intent != "unknown":
                    return intent
                _log.info("LLM returned unknown intent; falling back to rule parser")
            except OllamaError as exc:
                _log.info("Ollama unavailable (%s); using rule-based parser", exc)

        return self.parser.parse(text)

    # ------------------------------------------------------------------ helpers

    def _validate_plan(self, raw: dict[str, Any], original_text: str) -> Intent:
        """Coerce an LLM's JSON plan into an :class:`Intent`.

        Any plan that references an unknown action, violates required-param
        constraints, or fails schema validation is downgraded to
        ``intent="unknown"`` so the executor never sees it.
        """
        steps_raw = raw.get("steps") or []
        if not isinstance(steps_raw, list):
            return Intent(intent="unknown", raw=original_text)

        steps: list[Step] = []
        for idx, step_raw in enumerate(steps_raw, start=1):
            if not isinstance(step_raw, dict):
                return Intent(intent="unknown", raw=original_text)
            action = step_raw.get("action")
            if not isinstance(action, str) or not self.registry.has(action):
                return Intent(intent="unknown", raw=original_text)
            params = step_raw.get("params") or {}
            if not isinstance(params, dict):
                return Intent(intent="unknown", raw=original_text)
            errors = self.registry.validate(action, params)
            if errors:
                return Intent(intent="unknown", raw=original_text)
            steps.append(Step(id=idx, action=action, params=params))

        if not steps:
            return Intent(intent="unknown", raw=original_text)
        intent = "multi_step_task" if len(steps) > 1 else "single_step"
        return Intent(intent=intent, steps=steps, raw=original_text)
