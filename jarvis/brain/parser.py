"""Deterministic rule-based intent parser.

Used as:

1. A fallback when no LLM is available
2. A pre-filter to keep trivial commands off the LLM hot-path

The parser NEVER synthesises arbitrary shell strings — it emits Intents
referencing whitelisted command names or returns ``intent="unknown"``.
"""
from __future__ import annotations

import re
import shlex
from typing import Any

from jarvis.commands.registry import CommandRegistry
from jarvis.core.types import Intent, Step

_OPEN_RE = re.compile(r"\b(open|launch|start)\s+(?P<target>[\w.\-+]+)\b", re.IGNORECASE)
_CLOSE_RE = re.compile(r"\b(close|kill|stop)\s+(?:pid\s+)?(?P<pid>\d+)\b", re.IGNORECASE)
_READ_RE = re.compile(r"\b(read|cat|show)\s+file\s+(?P<path>\S+)", re.IGNORECASE)
_LIST_RE = re.compile(r"\b(list|ls)\s+(?P<path>[\w./\-]+)", re.IGNORECASE)
_ECHO_RE = re.compile(r"\b(echo|say)\s+(?P<text>.+)", re.IGNORECASE)
_WAIT_RE = re.compile(r"\b(wait|sleep)\s+(?:for\s+)?(?P<seconds>\d+(?:\.\d+)?)\s*s?", re.IGNORECASE)
_SYSINFO_RE = re.compile(r"\b(system\s*info|os\s*info|uname)\b", re.IGNORECASE)
_SEARCH_RE = re.compile(r"\b(find|search)\s+(?P<pattern>\S+)(?:\s+in\s+(?P<path>\S+))?", re.IGNORECASE)


class RuleBasedParser:
    """Lightweight natural-language → :class:`Intent` mapper."""

    def __init__(self, registry: CommandRegistry) -> None:
        self.registry = registry

    def parse(self, text: str) -> Intent:
        """Parse a raw utterance into a structured :class:`Intent`.

        Compound utterances joined by ``" and "`` / ``" then "`` produce
        a ``multi_step_task`` intent.
        """
        text = (text or "").strip()
        if not text:
            return Intent(intent="unknown", raw=text)

        # Structured "cmd: name key=value ..." form — highest priority.
        if text.lower().startswith("cmd:"):
            step = self._parse_structured(text[4:].strip(), step_id=1)
            if step is not None:
                return Intent(intent="single_step", steps=[step], raw=text)
            return Intent(intent="unknown", raw=text)

        # Split into independent clauses.
        clauses = re.split(r"\s+(?:and then|then|and)\s+", text, flags=re.IGNORECASE)
        steps: list[Step] = []
        for idx, clause in enumerate(clauses, start=1):
            step = self._parse_clause(clause.strip(), step_id=idx)
            if step is None:
                return Intent(intent="unknown", raw=text)
            steps.append(step)

        if not steps:
            return Intent(intent="unknown", raw=text)
        intent = "multi_step_task" if len(steps) > 1 else "single_step"
        return Intent(intent=intent, steps=steps, raw=text)

    # ------------------------------------------------------------------ clauses

    def _parse_clause(self, clause: str, *, step_id: int) -> Step | None:
        if not clause:
            return None

        for regex, builder in (
            (_WAIT_RE, lambda m: ("wait", {"seconds": float(m["seconds"])})),
            (_OPEN_RE, lambda m: ("open_app", {"target": m["target"]})),
            (_CLOSE_RE, lambda m: ("close_app", {"pid": int(m["pid"])})),
            (_READ_RE, lambda m: ("read_file", {"path": m["path"]})),
            (_LIST_RE, lambda m: ("list_dir", {"path": m["path"]})),
            (_SYSINFO_RE, lambda _m: ("system_info", {})),
            (
                _SEARCH_RE,
                lambda m: (
                    "search_file",
                    {"pattern": m["pattern"], **({"path": m["path"]} if m["path"] else {})},
                ),
            ),
            (_ECHO_RE, lambda m: ("echo", {"text": m["text"].strip().strip("\"'")})),
        ):
            match = regex.search(clause)
            if match:
                action, params = builder(match)
                if self.registry.has(action):
                    return Step(id=step_id, action=action, params=params)
        return None

    def _parse_structured(self, payload: str, *, step_id: int) -> Step | None:
        """Parse ``name key=value key2="value with spaces"`` into a Step."""
        try:
            tokens = shlex.split(payload)
        except ValueError:
            return None
        if not tokens:
            return None
        name, rest = tokens[0], tokens[1:]
        if not self.registry.has(name):
            return None
        params: dict[str, Any] = {}
        for token in rest:
            if "=" not in token:
                return None
            key, _, value = token.partition("=")
            params[key] = _coerce(value)
        return Step(id=step_id, action=name, params=params)


def _coerce(raw: str) -> Any:
    if raw.lower() in {"true", "false"}:
        return raw.lower() == "true"
    try:
        if "." in raw:
            return float(raw)
        return int(raw)
    except ValueError:
        return raw
