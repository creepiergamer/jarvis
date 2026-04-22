from __future__ import annotations

import time

from jarvis.core.types import Intent, Step, TaskStatus
from jarvis.scheduler import ScheduledJob, Scheduler


async def test_scheduler_fires_due_job(engine, tmp_store):
    intent = Intent(
        intent="single_step", steps=[Step(id=1, action="echo", params={"text": "ok"})], raw="t"
    )
    # create_from_intent persists a PENDING task without running it.
    task = await engine.create_from_intent(intent)
    assert task.status == TaskStatus.PENDING

    sched = Scheduler(engine)
    sched.schedule(ScheduledJob(task_id=task.task_id, execute_at=time.time() - 1))
    fired = await sched.tick()
    assert len(fired) == 1
    reloaded = await tmp_store.load_task(task.task_id)
    assert reloaded is not None
    assert reloaded.status == TaskStatus.COMPLETED


async def test_scheduler_skips_future_jobs(engine):
    sched = Scheduler(engine)
    sched.schedule(ScheduledJob(task_id="nonexistent", execute_at=time.time() + 3600))
    fired = await sched.tick()
    assert fired == []


async def test_recurring_job_rearms(engine, tmp_store):
    intent = Intent(
        intent="single_step", steps=[Step(id=1, action="echo", params={"text": "ok"})], raw="t"
    )
    task = await engine.create_from_intent(intent)
    sched = Scheduler(engine)
    job = ScheduledJob(
        task_id=task.task_id, execute_at=time.time() - 1, repeat="hourly"
    )
    sched.schedule(job)
    await sched.tick()
    # Job should still be present, with execute_at pushed into the future.
    assert job.job_id in [j.job_id for j in sched.list_jobs()]
    assert job.execute_at > time.time()
