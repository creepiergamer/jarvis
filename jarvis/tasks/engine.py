"""Multi-step task engine.

Tasks are ordered lists of :class:`Step` objects.  The engine executes
them sequentially, persisting state after every transition so progress
survives restarts.

Design points
-------------

- Steps run one at a time; a HIGH-tier step pauses the task in
  ``AWAITING_CONFIRMATION`` until the caller re-invokes with
  ``confirmed=True``.
- A failed step retries up to ``max_retries`` times with a fixed delay.
  Persistent failure marks the step ``FAILED`` and the task ``FAILED``.
- All state is persisted via :class:`MemoryStore`; callers can drop a
  task and resume it later by ``task_id``.
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterable

from jarvis.commands.executor import CommandExecutor
from jarvis.core.types import Intent, Step, StepStatus, Task, TaskStatus
from jarvis.memory import MemoryStore

_log = logging.getLogger(__name__)


class TaskEngine:
    """Orchestrates execution of :class:`Task` objects."""

    def __init__(
        self,
        executor: CommandExecutor,
        store: MemoryStore,
        *,
        max_retries: int = 1,
        retry_delay_s: float = 0.5,
    ) -> None:
        self.executor = executor
        self.store = store
        self.max_retries = max_retries
        self.retry_delay_s = retry_delay_s

    # ------------------------------------------------------------------ creation

    async def create_from_intent(self, intent: Intent) -> Task:
        if intent.intent not in {"single_step", "multi_step_task"} or not intent.steps:
            raise ValueError(f"Intent is not executable: {intent.intent}")
        goal = intent.raw or intent.intent
        task = Task(goal=goal, steps=[s.model_copy() for s in intent.steps])
        await self.store.save_task(task)
        return task

    async def create_task(self, goal: str, steps: Iterable[Step]) -> Task:
        task = Task(goal=goal, steps=[s.model_copy() for s in steps])
        await self.store.save_task(task)
        return task

    # ------------------------------------------------------------------ execution

    async def run(self, task: Task, *, confirmed: bool = False) -> Task:
        """Run ``task`` from its current step to completion (or pause).

        ``confirmed`` applies only to the next HIGH-tier step encountered;
        any further HIGH-tier steps will pause again unless re-confirmed.
        """
        if task.status in {TaskStatus.COMPLETED, TaskStatus.CANCELLED}:
            return task

        task.status = TaskStatus.IN_PROGRESS
        task.touch()
        await self.store.save_task(task)

        while task.current_step < len(task.steps):
            step = task.steps[task.current_step]
            if step.status == StepStatus.COMPLETED:
                task.current_step += 1
                continue

            ok = await self._run_step(task, step, confirmed=confirmed)
            # ``confirmed`` is consumed by the first HIGH-tier step.
            confirmed = False

            if step.status == StepStatus.AWAITING_CONFIRMATION:
                task.status = TaskStatus.AWAITING_CONFIRMATION
                task.touch()
                await self.store.save_task(task)
                return task

            if not ok:
                task.status = TaskStatus.FAILED
                task.touch()
                await self.store.save_task(task)
                return task

            task.current_step += 1
            task.touch()
            await self.store.save_task(task)

        task.status = TaskStatus.COMPLETED
        task.touch()
        await self.store.save_task(task)
        return task

    async def resume(self, task_id: str, *, confirmed: bool = False) -> Task | None:
        task = await self.store.load_task(task_id)
        if task is None:
            return None
        return await self.run(task, confirmed=confirmed)

    async def cancel(self, task_id: str) -> Task | None:
        task = await self.store.load_task(task_id)
        if task is None:
            return None
        if task.status in {TaskStatus.COMPLETED, TaskStatus.FAILED}:
            return task
        task.status = TaskStatus.CANCELLED
        task.touch()
        await self.store.save_task(task)
        return task

    # ------------------------------------------------------------------ internals

    async def _run_step(self, task: Task, step: Step, *, confirmed: bool) -> bool:
        step.status = StepStatus.RUNNING
        step.attempts += 1
        task.touch()
        await self.store.save_task(task)

        result = await self.executor.execute(step.action, step.params, confirmed=confirmed)

        if result.meta.get("requires_confirmation"):
            step.status = StepStatus.AWAITING_CONFIRMATION
            step.error = result.error
            await self.store.save_task(task)
            return False

        if result.ok:
            step.status = StepStatus.COMPLETED
            step.result = result.value
            step.error = None
            await self.store.append_history(
                {
                    "task_id": task.task_id,
                    "step_id": step.id,
                    "action": step.action,
                    "ok": True,
                    "elapsed_s": result.elapsed_s,
                }
            )
            return True

        # Retry path.
        if step.attempts <= self.max_retries:
            _log.info(
                "Step %s/%s failed (%s); retry %d/%d",
                task.task_id,
                step.id,
                result.error,
                step.attempts,
                self.max_retries,
            )
            await asyncio.sleep(self.retry_delay_s)
            return await self._run_step(task, step, confirmed=False)

        step.status = StepStatus.FAILED
        step.error = result.error
        await self.store.append_history(
            {
                "task_id": task.task_id,
                "step_id": step.id,
                "action": step.action,
                "ok": False,
                "error": result.error,
            }
        )
        return False
