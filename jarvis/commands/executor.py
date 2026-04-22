"""Command executor.

The executor is the ONLY path between structured intents and real side
effects.  It enforces:

1. Whitelist membership (unknown commands are rejected)
2. Parameter presence (required params checked before dispatch)
3. Permission tiers (HIGH-tier commands require confirmation)
4. Timeout (global default, per-command override)
5. Uniform result reporting (no exceptions bubble out)
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from jarvis.commands.registry import CommandRegistry, CommandResult
from jarvis.core.types import PermissionTier

_log = logging.getLogger(__name__)


class CommandExecutor:
    """Executes whitelisted commands with safety rails."""

    def __init__(
        self,
        registry: CommandRegistry,
        *,
        default_timeout_s: float,
        confirm_threshold: int = PermissionTier.LOW.value,
    ) -> None:
        self.registry = registry
        self.default_timeout_s = default_timeout_s
        self.confirm_threshold = confirm_threshold

    async def execute(
        self,
        name: str,
        params: dict[str, Any] | None = None,
        *,
        confirmed: bool = False,
    ) -> CommandResult:
        params = dict(params or {})
        spec = self.registry.get(name)
        if spec is None:
            return CommandResult(ok=False, error=f"Unknown command: {name}")

        errors = self.registry.validate(name, params)
        if errors:
            return CommandResult(ok=False, error="; ".join(errors))

        if spec.permission.value > self.confirm_threshold and not confirmed:
            return CommandResult(
                ok=False,
                error=(
                    f"Command {name!r} (tier={spec.permission.name}) requires confirmation. "
                    f"Re-invoke with confirmed=True."
                ),
                meta={"requires_confirmation": True, "tier": spec.permission.name},
            )

        timeout = spec.timeout_s or self.default_timeout_s
        start = time.perf_counter()
        try:
            value = await asyncio.wait_for(spec.fn(params), timeout=timeout)
            elapsed = time.perf_counter() - start
            return CommandResult(ok=True, value=value, elapsed_s=elapsed)
        except (TimeoutError, asyncio.TimeoutError):  # noqa: UP041 — 3.10 alias differs
            elapsed = time.perf_counter() - start
            return CommandResult(
                ok=False,
                error=f"Command {name!r} timed out after {timeout:.1f}s",
                elapsed_s=elapsed,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 – we deliberately surface all errors as data
            elapsed = time.perf_counter() - start
            _log.exception("Command %s failed", name)
            return CommandResult(
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
                elapsed_s=elapsed,
            )
