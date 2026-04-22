from __future__ import annotations

from jarvis.commands.executor import CommandExecutor
from jarvis.commands.registry import CommandRegistry, CommandSpec
from jarvis.core.types import Intent, PermissionTier, Step, StepStatus, TaskStatus
from jarvis.tasks import TaskEngine


async def test_multi_step_task_completes(engine):
    intent = Intent(
        intent="multi_step_task",
        steps=[
            Step(id=1, action="echo", params={"text": "a"}),
            Step(id=2, action="echo", params={"text": "b"}),
        ],
        raw="echo a and echo b",
    )
    task = await engine.create_from_intent(intent)
    task = await engine.run(task)
    assert task.status == TaskStatus.COMPLETED
    assert all(s.status == StepStatus.COMPLETED for s in task.steps)


async def test_resume_from_persistence(engine, tmp_store):
    intent = Intent(
        intent="multi_step_task",
        steps=[
            Step(id=1, action="echo", params={"text": "a"}),
            Step(id=2, action="echo", params={"text": "b"}),
        ],
        raw="test",
    )
    task = await engine.create_from_intent(intent)
    # Manually complete step 1 and persist.
    task.steps[0].status = StepStatus.COMPLETED
    task.current_step = 1
    await tmp_store.save_task(task)

    resumed = await engine.resume(task.task_id)
    assert resumed is not None
    assert resumed.status == TaskStatus.COMPLETED
    assert resumed.steps[1].status == StepStatus.COMPLETED


async def test_failed_step_marks_task_failed(tmp_store):
    async def always_fail(_params):
        raise RuntimeError("boom")

    registry = CommandRegistry()
    registry.register(CommandSpec("fail", always_fail, PermissionTier.LOW, (), ""))
    registry.register(
        CommandSpec(
            "echo2",
            # lazy import to avoid circulars in tests
            (lambda p: __import__("jarvis.commands.builtins", fromlist=["cmd_echo"]).cmd_echo(p)),
            PermissionTier.LOW,
            ("text",),
            "",
        )
    )
    executor = CommandExecutor(
        registry, default_timeout_s=5.0, confirm_threshold=PermissionTier.LOW.value
    )
    engine = TaskEngine(executor, tmp_store, max_retries=0)
    intent = Intent(
        intent="multi_step_task",
        steps=[
            Step(id=1, action="echo2", params={"text": "hi"}),
            Step(id=2, action="fail", params={}),
            Step(id=3, action="echo2", params={"text": "unreachable"}),
        ],
        raw="test",
    )
    task = await engine.create_from_intent(intent)
    task = await engine.run(task)
    assert task.status == TaskStatus.FAILED
    assert task.steps[0].status == StepStatus.COMPLETED
    assert task.steps[1].status == StepStatus.FAILED
    assert task.steps[2].status == StepStatus.PENDING  # never reached


async def test_high_tier_pauses_for_confirmation(tmp_store):
    registry = CommandRegistry()

    async def dangerous(_params):
        return "did thing"

    registry.register(CommandSpec("danger", dangerous, PermissionTier.HIGH, (), ""))
    executor = CommandExecutor(
        registry, default_timeout_s=5.0, confirm_threshold=PermissionTier.LOW.value
    )
    engine = TaskEngine(executor, tmp_store, max_retries=0)

    intent = Intent(
        intent="single_step", steps=[Step(id=1, action="danger", params={})], raw="test"
    )
    task = await engine.create_from_intent(intent)
    task = await engine.run(task)
    assert task.status == TaskStatus.AWAITING_CONFIRMATION

    resumed = await engine.resume(task.task_id, confirmed=True)
    assert resumed is not None
    assert resumed.status == TaskStatus.COMPLETED
    assert resumed.steps[0].result == "did thing"
