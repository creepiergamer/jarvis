"""Built-in safe commands.

Each function here is a pure async coroutine that takes a params dict
and returns a JSON-serialisable result.  External side effects (spawning
apps, writing files, etc.) are intentionally narrow and validated.

NOTE: These commands NEVER execute free-form shell strings.  The closest
we come is ``run_script``, which only runs scripts whose absolute paths
are pre-registered in the user's allowed scripts preference.
"""
from __future__ import annotations

import asyncio
import os
import platform
import shutil
import subprocess
import urllib.parse
import webbrowser
from pathlib import Path
from typing import Any

from jarvis.commands.registry import CommandRegistry, CommandSpec
from jarvis.core.types import PermissionTier

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _resolve_safe_path(raw: str, *, base: Path | None = None) -> Path:
    """Resolve ``raw`` and ensure it stays under ``base`` (default: HOME).

    This is the single choke-point for file paths passed to JARVIS, so
    path-traversal attempts (``..``, symlink escapes) are blocked here.
    """
    base = (base or Path.home()).resolve()
    candidate = (base / raw).resolve() if not os.path.isabs(raw) else Path(raw).resolve()
    try:
        candidate.relative_to(base)
    except ValueError as exc:
        raise PermissionError(f"Path escapes base directory: {candidate}") from exc
    return candidate


# ---------------------------------------------------------------------------
# Command implementations
# ---------------------------------------------------------------------------


async def cmd_echo(params: dict[str, Any]) -> str:
    return str(params.get("text", ""))


async def cmd_wait(params: dict[str, Any]) -> dict[str, float]:
    seconds = float(params.get("seconds", 0))
    seconds = max(0.0, min(seconds, 60.0))  # hard cap
    await asyncio.sleep(seconds)
    return {"waited_s": seconds}


async def cmd_open_app(params: dict[str, Any]) -> dict[str, Any]:
    """Launch a GUI app by name.  We locate it via ``shutil.which`` so we
    never execute an arbitrary string as a shell command."""
    target = str(params["target"]).strip()
    if not target or any(ch in target for ch in " ;|&`$<>\n"):
        raise ValueError(f"Invalid app name: {target!r}")
    resolved = shutil.which(target)
    if resolved is None:
        raise FileNotFoundError(f"App not found on PATH: {target}")
    # Detach so JARVIS doesn't block on the app's lifetime.
    proc = await asyncio.create_subprocess_exec(
        resolved,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    return {"app": target, "path": resolved, "pid": proc.pid}


async def cmd_close_app(params: dict[str, Any]) -> dict[str, Any]:
    """Terminate a process by PID (must belong to the current user)."""
    pid = int(params["pid"])
    try:
        os.kill(pid, 15)  # SIGTERM
    except ProcessLookupError as exc:
        raise FileNotFoundError(f"No such process: {pid}") from exc
    return {"pid": pid, "signal": "SIGTERM"}


async def cmd_read_file(params: dict[str, Any]) -> dict[str, Any]:
    path = _resolve_safe_path(str(params["path"]))
    if not path.is_file():
        raise FileNotFoundError(str(path))
    # Size guard: refuse anything over 1 MiB to keep LLM context + logs sane.
    size = path.stat().st_size
    if size > 1_048_576:
        raise ValueError(f"File too large to read ({size} bytes > 1 MiB)")
    return {"path": str(path), "content": path.read_text(encoding="utf-8", errors="replace")}


async def cmd_write_file(params: dict[str, Any]) -> dict[str, Any]:
    path = _resolve_safe_path(str(params["path"]))
    content = str(params.get("content", ""))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return {"path": str(path), "bytes": len(content.encode("utf-8"))}


async def cmd_list_dir(params: dict[str, Any]) -> dict[str, Any]:
    path = _resolve_safe_path(str(params.get("path", ".")))
    if not path.is_dir():
        raise NotADirectoryError(str(path))
    entries = sorted(p.name + ("/" if p.is_dir() else "") for p in path.iterdir())
    return {"path": str(path), "entries": entries}


async def cmd_search_file(params: dict[str, Any]) -> dict[str, Any]:
    """Glob for files matching ``pattern`` under ``path`` (default: HOME)."""
    path = _resolve_safe_path(str(params.get("path", ".")))
    pattern = str(params["pattern"])
    matches = [str(p) for p in path.rglob(pattern)]
    # Bound to avoid dumping a disk into the log.
    return {"path": str(path), "pattern": pattern, "matches": matches[:200]}


async def cmd_run_script(params: dict[str, Any]) -> dict[str, Any]:
    """Run a script whose absolute path has been pre-registered.

    The registry is stored in the user's preferences under
    ``allowed_scripts`` as a list of absolute paths.  Any path not in
    that list is rejected — the AI cannot add to the list itself.
    """
    # Late import to avoid a circular dependency with MemoryStore.
    from jarvis.config import CONFIG
    from jarvis.memory import MemoryStore

    store = MemoryStore(CONFIG.data_dir)
    allowed = await store.get_pref("allowed_scripts", default=[])
    script = str(params["script"])
    if script not in allowed:
        raise PermissionError(f"Script not in allowed_scripts: {script}")
    if not Path(script).is_file():
        raise FileNotFoundError(script)
    proc = await asyncio.create_subprocess_exec(
        script,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    stdout, stderr = await proc.communicate()
    return {
        "script": script,
        "returncode": proc.returncode,
        "stdout": stdout.decode("utf-8", errors="replace")[:4000],
        "stderr": stderr.decode("utf-8", errors="replace")[:4000],
    }


_URL_SCHEMES = ("http://", "https://")


async def cmd_open_url(params: dict[str, Any]) -> dict[str, Any]:
    """Open a URL in the system's default browser.

    Any URL shorthand resolution (e.g. "daily" → "https://dailymail.co.uk")
    is handled by the caller / agent; this command only accepts fully-
    qualified URLs starting with http(s).
    """
    url = str(params["url"]).strip()
    if not url.startswith(_URL_SCHEMES):
        raise ValueError(f"URL must start with http:// or https:// — got {url!r}")
    # webbrowser.open is synchronous but quick; offload to avoid blocking the loop.
    ok = await asyncio.to_thread(webbrowser.open, url, 2, True)
    return {"url": url, "opened": bool(ok)}


async def cmd_search_web(params: dict[str, Any]) -> dict[str, Any]:
    """Open a web-search results page for ``query`` in the browser.

    Uses DuckDuckGo by default (no API key, no tracker).  Acts as a
    fallback for conversational requests where the agent doesn't know an
    exact URL.
    """
    query = str(params["query"]).strip()
    if not query:
        raise ValueError("query must not be empty")
    engine = str(params.get("engine", "duckduckgo")).lower()
    engines = {
        "duckduckgo": "https://duckduckgo.com/?q=",
        "google": "https://www.google.com/search?q=",
        "bing": "https://www.bing.com/search?q=",
    }
    base = engines.get(engine, engines["duckduckgo"])
    url = base + urllib.parse.quote_plus(query)
    ok = await asyncio.to_thread(webbrowser.open, url, 2, True)
    return {"url": url, "query": query, "engine": engine, "opened": bool(ok)}


async def cmd_system_info(_: dict[str, Any]) -> dict[str, Any]:
    return {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "python": platform.python_version(),
    }


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


def register_builtins(registry: CommandRegistry) -> None:
    """Register the default safe command set on ``registry``."""

    specs = [
        CommandSpec("echo", cmd_echo, PermissionTier.LOW, ("text",), "Echo text back."),
        CommandSpec("wait", cmd_wait, PermissionTier.LOW, ("seconds",), "Pause execution."),
        CommandSpec(
            "open_app",
            cmd_open_app,
            PermissionTier.LOW,
            ("target",),
            "Launch a GUI application by name (must be on PATH).",
        ),
        CommandSpec(
            "close_app",
            cmd_close_app,
            PermissionTier.MEDIUM,
            ("pid",),
            "Terminate a process by PID (SIGTERM).",
        ),
        CommandSpec(
            "read_file",
            cmd_read_file,
            PermissionTier.LOW,
            ("path",),
            "Read a file under $HOME.",
        ),
        CommandSpec(
            "write_file",
            cmd_write_file,
            PermissionTier.MEDIUM,
            ("path",),
            "Write a file under $HOME.",
        ),
        CommandSpec(
            "list_dir",
            cmd_list_dir,
            PermissionTier.LOW,
            (),
            "List directory entries under $HOME.",
        ),
        CommandSpec(
            "search_file",
            cmd_search_file,
            PermissionTier.LOW,
            ("pattern",),
            "Glob for files under a directory.",
        ),
        CommandSpec(
            "run_script",
            cmd_run_script,
            PermissionTier.HIGH,
            ("script",),
            "Run a pre-registered script from preferences.allowed_scripts.",
        ),
        CommandSpec(
            "open_url",
            cmd_open_url,
            PermissionTier.LOW,
            ("url",),
            "Open an http(s) URL in the default browser.",
        ),
        CommandSpec(
            "search_web",
            cmd_search_web,
            PermissionTier.LOW,
            ("query",),
            "Open a DuckDuckGo/Google/Bing results page for a query.",
        ),
        CommandSpec(
            "system_info",
            cmd_system_info,
            PermissionTier.LOW,
            (),
            "Return basic OS / Python info.",
        ),
    ]
    for spec in specs:
        registry.register(spec)


def build_default_registry() -> CommandRegistry:
    registry = CommandRegistry()
    register_builtins(registry)
    return registry
