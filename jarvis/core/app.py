"""Application wiring.

Builds and holds the long-lived singletons (registry, executor, engine,
scheduler, brain, memory) so both the CLI and API share the same state.
"""
from __future__ import annotations

from dataclasses import dataclass

from jarvis.brain import IntelligenceLayer, OllamaClient, RuleBasedParser
from jarvis.commands import CommandExecutor
from jarvis.commands.builtins import build_default_registry
from jarvis.commands.registry import CommandRegistry
from jarvis.config import CONFIG, Config
from jarvis.core.types import Intent, Task
from jarvis.memory import MemoryStore
from jarvis.scheduler import Scheduler
from jarvis.tasks import TaskEngine


@dataclass
class JarvisApp:
    """Composite root — all the wired-together services."""

    config: Config
    registry: CommandRegistry
    executor: CommandExecutor
    store: MemoryStore
    brain: IntelligenceLayer
    engine: TaskEngine
    scheduler: Scheduler

    async def handle_utterance(self, text: str, *, confirmed: bool = False) -> tuple[Intent, Task | None]:
        """End-to-end: interpret ``text`` and run the resulting task.

        Returns ``(intent, task)`` where ``task`` is ``None`` if the intent
        was not executable.
        """
        intent = await self.brain.interpret(text)
        if intent.intent in {"single_step", "multi_step_task"} and intent.steps:
            task = await self.engine.create_from_intent(intent)
            task = await self.engine.run(task, confirmed=confirmed)
            return intent, task
        return intent, None


def build_app(config: Config | None = None) -> JarvisApp:
    cfg = config or CONFIG
    registry = build_default_registry()
    executor = CommandExecutor(
        registry,
        default_timeout_s=cfg.step_timeout_s,
        confirm_threshold=cfg.confirm_threshold,
    )
    store = MemoryStore(cfg.data_dir)
    parser = RuleBasedParser(registry)
    ollama = (
        OllamaClient(cfg.ollama_url, cfg.ollama_model, cfg.ollama_timeout_s)
        if cfg.use_ollama
        else None
    )
    brain = IntelligenceLayer(registry, parser, ollama=ollama)
    engine = TaskEngine(executor, store)
    scheduler = Scheduler(engine)
    return JarvisApp(
        config=cfg,
        registry=registry,
        executor=executor,
        store=store,
        brain=brain,
        engine=engine,
        scheduler=scheduler,
    )
