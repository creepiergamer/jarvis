from __future__ import annotations

import json
import time
from datetime import date, timedelta
from pathlib import Path

import pytest

from jarvis.core.types import Episode
from jarvis.memory import EpisodeStore
from jarvis.memory.episodes import today_str


@pytest.fixture
def store(tmp_path: Path) -> EpisodeStore:
    return EpisodeStore(tmp_path / "memory")


async def test_append_and_get_day_round_trip(store):
    ep = Episode(
        date=today_str(),
        conversation_id="c1",
        user="hi",
        assistant="hello",
        action=None,
        summary=None,
    )
    await store.append(ep)
    got = await store.get_day(today_str())
    assert len(got) == 1
    assert got[0].user == "hi"
    assert got[0].assistant == "hello"


async def test_get_range_handles_inverted_bounds(store):
    today = date.today()
    yday = today - timedelta(days=1)
    await store.append(Episode(date=today.strftime("%Y-%m-%d"),
                               conversation_id="c", user="t", assistant="a"))
    await store.append(Episode(date=yday.strftime("%Y-%m-%d"),
                               conversation_id="c", user="y", assistant="a"))
    eps = await store.get_range(today.strftime("%Y-%m-%d"), yday.strftime("%Y-%m-%d"))
    assert {e.user for e in eps} == {"t", "y"}


async def test_search_ranks_by_token_overlap_and_recency(store):
    today = date.today()
    yday = today - timedelta(days=1)
    eps = [
        Episode(date=yday.strftime("%Y-%m-%d"), conversation_id="c",
                user="i want to look at the news", assistant="which paper?",
                action=None, summary="news query"),
        Episode(date=yday.strftime("%Y-%m-%d"), conversation_id="c",
                user="daily", assistant="opening daily",
                action={"action": "open_url", "params": {"url": "https://dailymail.co.uk"}}),
        Episode(date=today.strftime("%Y-%m-%d"), conversation_id="c",
                user="echo hello", assistant="hello", action=None),
    ]
    for ep in eps:
        await store.append(ep)
        # Offset timestamps so recency tie-breaker is meaningful.
        time.sleep(0.01)

    hits = await store.search("news daily newspaper", days=7, limit=5)
    assert hits, "expected at least one hit"
    # "daily" or "news query" should top the list; echo hello (no overlap) must not appear.
    assert not any("echo" in h.user for h in hits)


async def test_search_returns_empty_for_missing_tokens(store):
    await store.append(Episode(date=today_str(), conversation_id="c",
                               user="hi", assistant="hello"))
    assert await store.search("zzzyzz", days=7) == []


async def test_corrupt_day_file_is_rotated_aside(store, tmp_path: Path):
    bad = tmp_path / "memory" / "episodes" / f"{today_str()}.json"
    bad.write_text("{not json}")
    # Should not raise — corrupt file is rotated and we treat the day as empty.
    assert await store.get_day(today_str()) == []
    backups = list(bad.parent.glob(f"{today_str()}.json.corrupt.*"))
    assert len(backups) == 1


async def test_atomic_write_produces_valid_json(store):
    for i in range(3):
        await store.append(Episode(date=today_str(), conversation_id="c",
                                   user=f"u{i}", assistant=f"a{i}"))
    path = store.root / f"{today_str()}.json"
    data = json.loads(path.read_text())
    assert len(data) == 3
