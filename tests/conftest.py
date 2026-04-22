from __future__ import annotations

from pathlib import Path

import pytest

from jarvis.commands.builtins import build_default_registry
from jarvis.commands.executor import CommandExecutor
from jarvis.core.types import PermissionTier
from jarvis.memory import MemoryStore
from jarvis.tasks import TaskEngine


@pytest.fixture
def tmp_store(tmp_path: Path) -> MemoryStore:
    return MemoryStore(tmp_path / "memory")


@pytest.fixture
def registry():
    return build_default_registry()


@pytest.fixture
def executor(registry):
    return CommandExecutor(
        registry,
        default_timeout_s=5.0,
        confirm_threshold=PermissionTier.LOW.value,
    )


@pytest.fixture
def engine(executor, tmp_store):
    return TaskEngine(executor, tmp_store, max_retries=0)
