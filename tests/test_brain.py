from __future__ import annotations

import pytest

from jarvis.brain.intelligence import IntelligenceLayer
from jarvis.brain.ollama import OllamaError
from jarvis.brain.parser import RuleBasedParser


class _StubOllama:
    def __init__(self, plan=None, raise_exc: Exception | None = None):
        self._plan = plan
        self._raise = raise_exc

    async def generate_plan(self, text: str, allowed_actions):
        if self._raise is not None:
            raise self._raise
        return self._plan


async def test_llm_plan_used_when_valid(registry):
    brain = IntelligenceLayer(
        registry,
        RuleBasedParser(registry),
        ollama=_StubOllama(
            plan={
                "intent": "multi_step_task",
                "steps": [
                    {"id": 1, "action": "echo", "params": {"text": "x"}},
                    {"id": 2, "action": "wait", "params": {"seconds": 0}},
                ],
            }
        ),
    )
    intent = await brain.interpret("doesn't matter — LLM is stubbed")
    assert intent.intent == "multi_step_task"
    assert [s.action for s in intent.steps] == ["echo", "wait"]


async def test_llm_plan_with_unknown_action_falls_back(registry):
    brain = IntelligenceLayer(
        registry,
        RuleBasedParser(registry),
        ollama=_StubOllama(
            plan={
                "intent": "single_step",
                "steps": [{"id": 1, "action": "format_disk", "params": {}}],
            }
        ),
    )
    intent = await brain.interpret("open chrome")
    # LLM plan rejected → rule parser handles "open chrome".
    assert intent.intent == "single_step"
    assert intent.steps[0].action == "open_app"


async def test_llm_error_falls_back_to_parser(registry):
    brain = IntelligenceLayer(
        registry,
        RuleBasedParser(registry),
        ollama=_StubOllama(raise_exc=OllamaError("down")),
    )
    intent = await brain.interpret("echo hi")
    assert intent.intent == "single_step"
    assert intent.steps[0].action == "echo"


@pytest.mark.parametrize(
    "plan",
    [
        {"intent": "single_step", "steps": [{"action": "echo"}]},  # missing params key
        {"intent": "single_step", "steps": "nope"},  # steps not a list
        {"steps": []},  # no intent
    ],
)
async def test_malformed_plans_fall_back(registry, plan):
    brain = IntelligenceLayer(
        registry,
        RuleBasedParser(registry),
        ollama=_StubOllama(plan=plan),
    )
    intent = await brain.interpret("open chrome")
    # Falls through to rule parser.
    assert intent.steps and intent.steps[0].action == "open_app"
