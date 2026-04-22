"""Strict command whitelist.

All actions executable by JARVIS live in a :class:`CommandRegistry`.
The AI cannot invoke any behaviour not registered here, and each
command declares its required parameters and permission tier.
"""
from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from jarvis.core.types import PermissionTier

CommandFn = Callable[[dict[str, Any]], Awaitable[Any]]


@dataclass(frozen=True)
class CommandSpec:
    """Declarative description of a whitelisted command."""

    name: str
    fn: CommandFn
    permission: PermissionTier = PermissionTier.LOW
    required_params: tuple[str, ...] = ()
    description: str = ""
    # Optional timeout override (seconds).  ``None`` means use global default.
    timeout_s: float | None = None


class CommandRegistry:
    """Registry of whitelisted commands."""

    def __init__(self) -> None:
        self._commands: dict[str, CommandSpec] = {}

    def register(self, spec: CommandSpec) -> None:
        if spec.name in self._commands:
            raise ValueError(f"Command already registered: {spec.name}")
        self._commands[spec.name] = spec

    def get(self, name: str) -> CommandSpec | None:
        return self._commands.get(name)

    def has(self, name: str) -> bool:
        return name in self._commands

    def names(self) -> list[str]:
        return sorted(self._commands)

    def all(self) -> list[CommandSpec]:
        return list(self._commands.values())

    def validate(self, name: str, params: dict[str, Any]) -> list[str]:
        """Return a list of validation errors for ``params``.

        An empty list means the parameters satisfy the spec.
        """
        spec = self._commands.get(name)
        if spec is None:
            return [f"Unknown command: {name}"]
        errors: list[str] = []
        for required in spec.required_params:
            if required not in params:
                errors.append(f"Missing required param: {required}")
        return errors


@dataclass
class CommandResult:
    """Outcome of executing a single command."""

    ok: bool
    value: Any = None
    error: str | None = None
    elapsed_s: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)
