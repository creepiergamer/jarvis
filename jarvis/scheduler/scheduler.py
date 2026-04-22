"""Background scheduler for delayed and recurring tasks.

A :class:`ScheduledJob` points at an existing :class:`Task` by id and
declares when to run it.  The scheduler polls at a fixed interval; jobs
whose ``execute_at`` has passed are dispatched to the task engine.  A
job with ``repeat`` set re-arms itself after each run.
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Literal

from jarvis.tasks.engine import TaskEngine

_log = logging.getLogger(__name__)

Repeat = Literal["once", "hourly", "daily", "weekly"]
_INTERVALS: dict[str, float] = {
    "hourly": 3600.0,
    "daily": 86400.0,
    "weekly": 7 * 86400.0,
}


@dataclass
class ScheduledJob:
    task_id: str
    execute_at: float
    repeat: Repeat = "once"
    job_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    last_run_at: float | None = None

    def due(self, now: float) -> bool:
        return now >= self.execute_at

    def advance(self) -> bool:
        """Advance ``execute_at`` for recurring jobs.  Returns ``True``
        if the job should remain scheduled, ``False`` to drop it."""
        if self.repeat == "once":
            return False
        interval = _INTERVALS[self.repeat]
        # Walk forward in case we missed several intervals (e.g. after a sleep).
        now = time.time()
        while self.execute_at <= now:
            self.execute_at += interval
        return True


class Scheduler:
    """In-memory scheduler with a background asyncio poll loop."""

    def __init__(self, engine: TaskEngine, *, poll_interval_s: float = 1.0) -> None:
        self.engine = engine
        self.poll_interval_s = poll_interval_s
        self._jobs: dict[str, ScheduledJob] = {}
        self._task: asyncio.Task[None] | None = None
        self._stop = asyncio.Event()

    # --------------------------------------------------------------- job mgmt

    def schedule(self, job: ScheduledJob) -> str:
        self._jobs[job.job_id] = job
        return job.job_id

    def cancel(self, job_id: str) -> bool:
        return self._jobs.pop(job_id, None) is not None

    def list_jobs(self) -> list[ScheduledJob]:
        return list(self._jobs.values())

    # --------------------------------------------------------------- lifecycle

    async def start(self) -> None:
        if self._task is not None:
            return
        self._stop.clear()
        self._task = asyncio.create_task(self._run(), name="jarvis-scheduler")

    async def stop(self) -> None:
        self._stop.set()
        if self._task is not None:
            await self._task
            self._task = None

    async def tick(self) -> list[str]:
        """Run one iteration synchronously.  Returns the job IDs that fired.

        Exposed primarily for tests so we don't depend on wall-clock sleeps.
        """
        now = time.time()
        fired: list[str] = []
        for job in list(self._jobs.values()):
            if not job.due(now):
                continue
            fired.append(job.job_id)
            await self._dispatch(job)
            if not job.advance():
                self._jobs.pop(job.job_id, None)
        return fired

    # --------------------------------------------------------------- internals

    async def _run(self) -> None:
        while not self._stop.is_set():
            try:
                await self.tick()
            except Exception:  # noqa: BLE001
                _log.exception("Scheduler tick failed")
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.poll_interval_s)
            except (TimeoutError, asyncio.TimeoutError):  # noqa: UP041 — 3.10 alias differs
                continue

    async def _dispatch(self, job: ScheduledJob) -> None:
        job.last_run_at = time.time()
        try:
            await self.engine.resume(job.task_id)
        except Exception:  # noqa: BLE001
            _log.exception("Scheduled task %s failed", job.task_id)
