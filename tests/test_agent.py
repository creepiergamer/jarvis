from __future__ import annotations

from pathlib import Path

import pytest

from jarvis.brain.agent import Agent
from jarvis.brain.ollama import OllamaError
from jarvis.commands.builtins import build_default_registry
from jarvis.commands.executor import CommandExecutor
from jarvis.core.types import Conversation, Episode, PermissionTier
from jarvis.memory import EpisodeStore, MemoryStore
from jarvis.memory.episodes import today_str
from jarvis.tasks import TaskEngine


class StubOllama:
    """Queue-backed stub that returns each scripted response in order."""

    def __init__(self, responses: list[dict | Exception]):
        self._responses = list(responses)
        self.calls: list[dict] = []

    async def chat_json(self, *, system, history, user):
        self.calls.append({"system": system, "history": list(history), "user": user})
        if not self._responses:
            raise AssertionError("StubOllama ran out of scripted responses")
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    # Intelligence layer calls .generate_plan; unused here but required by type.
    async def generate_plan(self, text, allowed_actions):  # pragma: no cover
        return {"intent": "unknown", "steps": []}


@pytest.fixture
def agent_factory(tmp_path: Path):
    def _make(responses):
        registry = build_default_registry()
        executor = CommandExecutor(
            registry, default_timeout_s=5.0, confirm_threshold=PermissionTier.LOW.value
        )
        store = MemoryStore(tmp_path / "memory")
        episodes = EpisodeStore(tmp_path / "memory")
        engine = TaskEngine(executor, store, max_retries=0)
        ollama = StubOllama(responses)
        agent = Agent(
            ollama=ollama,  # type: ignore[arg-type]
            registry=registry,
            engine=engine,
            store=store,
            episodes=episodes,
            history_window=3,
            recall_days=7,
        )
        return agent, ollama, store, episodes

    return _make


async def test_reply_move_appends_history_and_persists_episode(agent_factory):
    agent, _ollama, store, episodes = agent_factory(
        [{"move": "reply", "text": "Hello there."}]
    )
    conv = Conversation(user_name="Rihan")
    turn = await agent.step(conv, "hi")
    assert turn.move == "reply"
    assert turn.reply == "Hello there."
    assert [t.role for t in conv.history] == ["user", "assistant"]
    assert conv.pending_question is None
    saved = await store.load_conversation(conv.conversation_id)
    assert saved is not None and saved.history[-1].content == "Hello there."
    eps = await episodes.get_day(today_str())
    assert eps and eps[-1].assistant == "Hello there." and eps[-1].user == "hi"


async def test_clarify_move_sets_pending_question(agent_factory):
    agent, _ollama, _store, _episodes = agent_factory(
        [{"move": "clarify", "text": "Which newspaper would you like?"}]
    )
    conv = Conversation()
    turn = await agent.step(conv, "i want the news")
    assert turn.move == "clarify"
    assert turn.clarifying_question == "Which newspaper would you like?"
    assert conv.pending_question == "Which newspaper would you like?"


async def test_clarify_then_act_multi_turn_flow(agent_factory):
    agent, ollama, _store, _episodes = agent_factory(
        [
            {"move": "clarify", "text": "Which newspaper, Sir?"},
            {
                "move": "act",
                "preamble": "Opening The Daily now.",
                "steps": [
                    {
                        "action": "open_url",
                        "params": {"url": "https://dailymail.co.uk"},
                    }
                ],
            },
        ]
    )
    conv = Conversation(user_name="Rihan")
    first = await agent.step(conv, "look at the news")
    assert first.move == "clarify" and conv.pending_question is not None

    second = await agent.step(conv, "daily")
    assert second.move == "act"
    assert conv.pending_question is None  # consumed on the next turn
    assert second.task is not None
    assert second.task.steps[0].action == "open_url"
    # The second LLM call should have been told about the pending question.
    assert any("PENDING_QUESTION" in c["user"] for c in ollama.calls)


async def test_act_rejects_unknown_action(agent_factory):
    agent, _ollama, _store, _episodes = agent_factory(
        [
            {
                "move": "act",
                "preamble": "Formatting disk.",
                "steps": [{"action": "format_disk", "params": {}}],
            }
        ]
    )
    conv = Conversation()
    turn = await agent.step(conv, "go nuts")
    # Unknown action must downgrade to a plain reply (no task created).
    assert turn.move == "reply"
    assert turn.task is None


async def test_act_rejects_missing_required_params(agent_factory):
    agent, _ollama, _store, _episodes = agent_factory(
        [
            {
                "move": "act",
                "preamble": "Opening.",
                "steps": [{"action": "open_url", "params": {}}],  # missing 'url'
            }
        ]
    )
    conv = Conversation()
    turn = await agent.step(conv, "open it")
    assert turn.move == "reply"
    assert turn.task is None


async def test_recall_searches_episodes_and_replies(agent_factory):
    agent, _ollama, _store, episodes = agent_factory(
        [
            # The LLM rewrites the vague user query into a keyword-rich recall question.
            {"move": "recall", "question": "daily newspaper news opening"},
            {"move": "reply", "text": "Yesterday you read The Daily."},
        ]
    )
    await episodes.append(
        Episode(
            date=today_str(),
            conversation_id="cX",
            user="daily",
            assistant="Opening The Daily now.",
            action={"action": "open_url", "params": {"url": "https://dailymail.co.uk"}},
        )
    )
    conv = Conversation()
    turn = await agent.step(conv, "do you remember what we did yesterday?")
    assert turn.move == "recall"
    assert turn.reply == "Yesterday you read The Daily."
    assert len(turn.recalled) >= 1


async def test_recall_with_no_hits_returns_polite_nope(agent_factory):
    agent, _ollama, _store, _episodes = agent_factory(
        [{"move": "recall", "question": "zzz"}]
    )
    conv = Conversation()
    turn = await agent.step(conv, "what did we talk about zyxwvu?")
    assert turn.move == "recall"
    assert "don't recall" in (turn.reply or "")


async def test_llm_failure_produces_graceful_error_turn(agent_factory):
    agent, _ollama, _store, _episodes = agent_factory([OllamaError("down")])
    conv = Conversation()
    turn = await agent.step(conv, "hi")
    assert turn.move == "error"
    assert turn.reply is not None and "trouble" in turn.reply.lower()


async def test_unknown_move_falls_back_to_rephrase(agent_factory):
    agent, _ollama, _store, _episodes = agent_factory(
        [{"move": "explode", "text": "…"}]
    )
    conv = Conversation()
    turn = await agent.step(conv, "hi")
    assert turn.move == "error"
    assert "rephrase" in (turn.reply or "").lower() or "understand" in (turn.reply or "").lower()
