from __future__ import annotations

from jarvis.core.types import Intent, Step
from jarvis.tasks.macros import MacroStore


async def test_save_and_expand(tmp_store):
    macros = MacroStore(tmp_store)
    await macros.save(
        "gaming_mode",
        [
            Step(id=1, action="open_app", params={"target": "steam"}),
            Step(id=2, action="open_app", params={"target": "discord"}),
        ],
    )
    intent = Intent(intent="macro", target="gaming_mode", raw="gaming mode")
    expanded = await macros.expand(intent)
    assert expanded.intent == "multi_step_task"
    assert [s.action for s in expanded.steps] == ["open_app", "open_app"]
    assert [s.id for s in expanded.steps] == [1, 2]


async def test_expand_unknown_macro(tmp_store):
    macros = MacroStore(tmp_store)
    intent = Intent(intent="macro", target="nope", raw="nope")
    expanded = await macros.expand(intent)
    assert expanded.intent == "unknown"


async def test_delete(tmp_store):
    macros = MacroStore(tmp_store)
    await macros.save("x", [Step(id=1, action="echo", params={"text": "a"})])
    assert "x" in await macros.list()
    assert await macros.delete("x") is True
    assert await macros.delete("x") is False
