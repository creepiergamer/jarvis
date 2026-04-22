"""Application wiring.

Builds and holds the long-lived singletons (registry, executor, engine,
scheduler, brain, memory) so both the CLI and API share the same state.
"""
from __future__ import annotations

from dataclasses import dataclass

from jarvis.brain import (
    Agent,
    AgentTurn,
    ChatService,
    IntelligenceLayer,
    OllamaClient,
    RuleBasedParser,
)
from jarvis.commands import CommandExecutor
from jarvis.commands.builtins import build_default_registry
from jarvis.commands.registry import CommandRegistry
from jarvis.config import CONFIG, Config
from jarvis.core.types import ChatTurn, Conversation, Intent, Task
from jarvis.memory import EpisodeStore, MemoryStore
from jarvis.scheduler import Scheduler
from jarvis.tasks import TaskEngine


@dataclass
class UtteranceResult:
    """Outcome of a single utterance through the full pipeline."""

    intent: Intent
    task: Task | None = None
    reply: str | None = None
    agent_turn: AgentTurn | None = None
    conversation_id: str | None = None


@dataclass
class JarvisApp:
    """Composite root — all the wired-together services."""

    config: Config
    registry: CommandRegistry
    executor: CommandExecutor
    store: MemoryStore
    episodes: EpisodeStore
    brain: IntelligenceLayer
    engine: TaskEngine
    scheduler: Scheduler
    chat: ChatService | None = None
    agent: Agent | None = None

    async def handle_utterance(
        self, text: str, *, confirmed: bool = False
    ) -> UtteranceResult:
        """Single-utterance classic pipeline (no conversation state)."""
        intent = await self.brain.interpret(text)
        if intent.intent in {"single_step", "multi_step_task"} and intent.steps:
            task = await self.engine.create_from_intent(intent)
            task = await self.engine.run(task, confirmed=confirmed)
            return UtteranceResult(intent=intent, task=task)

        reply = None
        if self.chat is not None and text.strip():
            reply = await self.chat.reply(text)
            if reply:
                await self.store.append_chat(ChatTurn(role="user", content=text))
                await self.store.append_chat(ChatTurn(role="assistant", content=reply))
        return UtteranceResult(intent=intent, reply=reply)

    async def handle_agent_turn(
        self,
        text: str,
        *,
        conversation_id: str | None = None,
        user_name: str | None = None,
    ) -> UtteranceResult:
        """Multi-turn agentic pipeline.

        Creates or loads a :class:`Conversation`, runs one agent step,
        and returns a result that may contain any of:

        - ``reply`` — a natural-language response to print
        - ``task`` — a task the agent created + executed
        - ``agent_turn`` — full structured move (``act``/``clarify``/``recall``/…)
        """
        if self.agent is None:
            raise RuntimeError("Agent mode is disabled (JARVIS_ENABLE_AGENT=0 or no LLM).")

        conv: Conversation | None = None
        if conversation_id:
            conv = await self.store.load_conversation(conversation_id)
        if conv is None:
            conv = Conversation(user_name=user_name or self.config.user_name)
        elif user_name and not conv.user_name:
            conv.user_name = user_name

        turn = await self.agent.step(conv, text)
        intent = Intent(intent=turn.move, raw=text)
        return UtteranceResult(
            intent=intent,
            task=turn.task,
            reply=turn.reply,
            agent_turn=turn,
            conversation_id=conv.conversation_id,
        )


def build_app(config: Config | None = None) -> JarvisApp:
    cfg = config or CONFIG
    registry = build_default_registry()
    executor = CommandExecutor(
        registry,
        default_timeout_s=cfg.step_timeout_s,
        confirm_threshold=cfg.confirm_threshold,
    )
    store = MemoryStore(cfg.data_dir)
    episodes = EpisodeStore(cfg.data_dir)
    parser = RuleBasedParser(registry)
    ollama = (
        OllamaClient(cfg.ollama_url, cfg.ollama_model, cfg.ollama_timeout_s)
        if cfg.use_ollama
        else None
    )
    brain = IntelligenceLayer(registry, parser, ollama=ollama)
    chat = ChatService(ollama, window=cfg.chat_window) if (ollama and cfg.enable_chat) else None
    engine = TaskEngine(executor, store)
    scheduler = Scheduler(engine)
    agent = (
        Agent(
            ollama=ollama,
            registry=registry,
            engine=engine,
            store=store,
            episodes=episodes,
            history_window=cfg.chat_window,
            recall_days=cfg.agent_recall_days,
        )
        if (ollama and cfg.enable_agent)
        else None
    )
    return JarvisApp(
        config=cfg,
        registry=registry,
        executor=executor,
        store=store,
        episodes=episodes,
        brain=brain,
        engine=engine,
        scheduler=scheduler,
        chat=chat,
        agent=agent,
    )
