from __future__ import annotations

from jarvis.core.types import Step, Task


async def test_task_round_trip(tmp_store):
    task = Task(goal="test", steps=[Step(id=1, action="echo", params={"text": "hi"})])
    await tmp_store.save_task(task)
    loaded = await tmp_store.load_task(task.task_id)
    assert loaded is not None
    assert loaded.goal == "test"
    assert loaded.steps[0].action == "echo"


async def test_preferences(tmp_store):
    await tmp_store.set_pref("theme", "dark")
    assert await tmp_store.get_pref("theme") == "dark"
    assert await tmp_store.get_pref("missing", "fallback") == "fallback"


async def test_history_bounded(tmp_store):
    for i in range(10):
        await tmp_store.append_history({"i": i})
    recent = await tmp_store.recent_history(limit=5)
    assert len(recent) == 5
    assert [e["i"] for e in recent] == [5, 6, 7, 8, 9]


async def test_corrupt_file_recovers(tmp_store, tmp_path):
    # Write garbage to the tasks file; subsequent reads should return empty.
    (tmp_store._tasks_path).write_text("{not json", encoding="utf-8")
    assert await tmp_store.list_tasks() == []
