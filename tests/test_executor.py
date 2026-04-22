from __future__ import annotations

from jarvis.commands.executor import CommandExecutor
from jarvis.commands.registry import CommandRegistry, CommandSpec
from jarvis.core.types import PermissionTier


async def test_unknown_command_rejected(executor):
    result = await executor.execute("no_such_command", {})
    assert not result.ok
    assert "Unknown command" in (result.error or "")


async def test_missing_params(executor):
    result = await executor.execute("open_app", {})
    assert not result.ok
    assert "Missing required param" in (result.error or "")


async def test_echo_runs(executor):
    result = await executor.execute("echo", {"text": "hi"})
    assert result.ok
    assert result.value == "hi"


async def test_high_tier_requires_confirmation(registry):
    executor = CommandExecutor(
        registry, default_timeout_s=5.0, confirm_threshold=PermissionTier.LOW.value
    )
    result = await executor.execute("run_script", {"script": "/nope"})
    assert not result.ok
    assert result.meta.get("requires_confirmation") is True


async def test_timeout_surfaces_as_error():
    async def slow(_params):
        import asyncio

        await asyncio.sleep(10)

    registry = CommandRegistry()
    registry.register(
        CommandSpec("slow", slow, PermissionTier.LOW, (), "slow test", timeout_s=0.05)
    )
    executor = CommandExecutor(
        registry, default_timeout_s=5.0, confirm_threshold=PermissionTier.LOW.value
    )
    result = await executor.execute("slow", {})
    assert not result.ok
    assert "timed out" in (result.error or "")


async def test_exceptions_reported_as_data(registry):
    # read_file on a missing path should produce an error result, not raise.
    executor = CommandExecutor(
        registry, default_timeout_s=5.0, confirm_threshold=PermissionTier.LOW.value
    )
    result = await executor.execute("read_file", {"path": "definitely_not_a_real_file.xyz"})
    assert not result.ok
    assert "FileNotFoundError" in (result.error or "")
