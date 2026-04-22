"""Long-term episodic memory.

Conversations and actions are summarised per-day into
``data/memory/episodes/<YYYY-MM-DD>.json`` so later sessions can answer
questions like "what did we do yesterday?" without scanning every turn
of every past conversation.

Retrieval is deliberately simple (date-range + tokenised keyword
overlap) so there are no external vector-DB deps — swap in embeddings
later if you want smarter recall.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import tempfile
import time
from datetime import date, datetime, timedelta
from pathlib import Path

from jarvis.core.types import Episode

_WORD_RE = re.compile(r"[a-z0-9]+")


def _today_str() -> str:
    return datetime.now().strftime("%Y-%m-%d")


def _tokens(text: str) -> set[str]:
    return set(_WORD_RE.findall(text.lower()))


class EpisodeStore:
    """Append-only, date-sharded episode log."""

    def __init__(self, data_dir: Path) -> None:
        self.root = Path(data_dir) / "episodes"
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = asyncio.Lock()

    def _path_for(self, day: str) -> Path:
        return self.root / f"{day}.json"

    async def append(self, episode: Episode) -> None:
        """Record ``episode`` under its date shard."""
        async with self._lock:
            path = self._path_for(episode.date)
            current = self._read(path)
            current.append(episode.model_dump(mode="json"))
            self._atomic_write(path, current)

    async def get_day(self, day: str) -> list[Episode]:
        """Return all episodes logged on ``day`` (YYYY-MM-DD)."""
        async with self._lock:
            raw = self._read(self._path_for(day))
        return [Episode.model_validate(e) for e in raw]

    async def get_range(self, start: str, end: str) -> list[Episode]:
        """All episodes between ``start`` and ``end`` inclusive (YYYY-MM-DD)."""
        try:
            start_d = datetime.strptime(start, "%Y-%m-%d").date()
            end_d = datetime.strptime(end, "%Y-%m-%d").date()
        except ValueError as exc:
            raise ValueError(f"bad date: {exc}") from exc
        if start_d > end_d:
            start_d, end_d = end_d, start_d
        out: list[Episode] = []
        cur = start_d
        while cur <= end_d:
            out.extend(await self.get_day(cur.strftime("%Y-%m-%d")))
            cur += timedelta(days=1)
        return out

    async def recent(self, days: int = 7) -> list[Episode]:
        """Episodes in the last ``days`` calendar days (including today)."""
        today = date.today()
        start = today - timedelta(days=max(0, days - 1))
        return await self.get_range(start.strftime("%Y-%m-%d"), today.strftime("%Y-%m-%d"))

    async def search(self, query: str, *, days: int = 30, limit: int = 10) -> list[Episode]:
        """Keyword search over the last ``days`` of episodes.

        Scores by simple token overlap between ``query`` and each
        episode's ``user + assistant + summary`` text; ties broken by
        recency.  Returns the top ``limit``.
        """
        want = _tokens(query)
        if not want:
            return []
        pool = await self.recent(days=days)

        def score(ep: Episode) -> tuple[int, float]:
            haystack = " ".join(filter(None, [ep.user, ep.assistant, ep.summary or ""]))
            overlap = len(want & _tokens(haystack))
            return (overlap, ep.ts)

        ranked = sorted((ep for ep in pool if score(ep)[0] > 0), key=score, reverse=True)
        return ranked[:limit]

    # ------------------------------------------------------------------ internal

    @staticmethod
    def _read(path: Path) -> list[dict]:
        if not path.exists():
            return []
        try:
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, list) else []
        except json.JSONDecodeError:
            backup = path.with_suffix(path.suffix + f".corrupt.{int(time.time())}")
            path.rename(backup)
            return []

    @staticmethod
    def _atomic_write(path: Path, data: list[dict]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, sort_keys=True, default=str)
            os.replace(tmp, path)
        except Exception:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise


def today_str() -> str:
    """Public helper for callers that need the local YYYY-MM-DD."""
    return _today_str()
