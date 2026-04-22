"""User-defined macros — saved named task templates.

Macros let a user bundle repeated step sequences under a short name.
They are stored in preferences under the ``macros`` key, and expanded
at intent-resolution time before execution.
"""
from __future__ import annotations

from typing import Any

from jarvis.core.types import Intent, Step
from jarvis.memory import MemoryStore


class MacroStore:
    """Persisted map of macro name → list of step templates."""

    KEY = "macros"

    def __init__(self, store: MemoryStore) -> None:
        self.store = store

    async def save(self, name: str, steps: list[Step]) -> None:
        macros = await self._load()
        macros[name] = [s.model_dump(mode="json") for s in steps]
        await self.store.set_pref(self.KEY, macros)

    async def delete(self, name: str) -> bool:
        macros = await self._load()
        if name not in macros:
            return False
        del macros[name]
        await self.store.set_pref(self.KEY, macros)
        return True

    async def get(self, name: str) -> list[Step] | None:
        macros = await self._load()
        raw = macros.get(name)
        if raw is None:
            return None
        return [Step.model_validate(s) for s in raw]

    async def list(self) -> list[str]:
        return sorted(await self._load())

    async def expand(self, intent: Intent) -> Intent:
        """If ``intent`` references a macro, return a fresh Intent with the
        macro's steps inlined.  Otherwise return ``intent`` unchanged."""
        if intent.intent != "macro" or not intent.target:
            return intent
        steps = await self.get(intent.target)
        if steps is None:
            return Intent(intent="unknown", raw=intent.raw)
        # Re-number steps to keep ids contiguous.
        renumbered = [Step(id=i + 1, action=s.action, params=s.params) for i, s in enumerate(steps)]
        return Intent(
            intent="multi_step_task" if len(renumbered) > 1 else "single_step",
            steps=renumbered,
            raw=intent.raw,
        )

    async def _load(self) -> dict[str, Any]:
        data = await self.store.get_pref(self.KEY, default={})
        return dict(data) if isinstance(data, dict) else {}
