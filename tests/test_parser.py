from __future__ import annotations

from jarvis.brain.parser import RuleBasedParser


def test_open_app(registry):
    intent = RuleBasedParser(registry).parse("Open chrome")
    assert intent.intent == "single_step"
    assert intent.steps[0].action == "open_app"
    assert intent.steps[0].params == {"target": "chrome"}


def test_multi_step_compound(registry):
    intent = RuleBasedParser(registry).parse("open chrome and wait 2s and echo hello")
    assert intent.intent == "multi_step_task"
    actions = [s.action for s in intent.steps]
    assert actions == ["open_app", "wait", "echo"]
    assert intent.steps[1].params["seconds"] == 2.0


def test_unknown_utterance(registry):
    intent = RuleBasedParser(registry).parse("please set fire to the router")
    assert intent.intent == "unknown"
    assert intent.steps == []


def test_structured_form(registry):
    intent = RuleBasedParser(registry).parse('cmd: echo text="hello world"')
    assert intent.intent == "single_step"
    assert intent.steps[0].action == "echo"
    assert intent.steps[0].params == {"text": "hello world"}


def test_structured_rejects_unknown(registry):
    assert RuleBasedParser(registry).parse("cmd: nope").intent == "unknown"
