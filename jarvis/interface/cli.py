"""Terminal interface for JARVIS.

Run ``python -m jarvis`` to enter an interactive REPL that feeds
utterances to the brain and prints the resulting intent + task.
"""
from __future__ import annotations

import asyncio
import json
import sys

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from jarvis.core.app import JarvisApp, UtteranceResult, build_app

console = Console()
app = typer.Typer(help="JARVIS controlled-execution assistant.", no_args_is_help=False)


def _render_result(jarvis: JarvisApp, result: UtteranceResult) -> None:
    intent, task, reply = result.intent, result.task, result.reply
    console.print(f"[bold cyan]intent[/]: {intent.intent}")
    if reply:
        console.print(Panel.fit(reply, title="jarvis", border_style="green"))
    if task is not None:
        _render_task(task)
        return
    if not reply:
        console.print("[yellow]No executable steps.[/]")


def _render_task(task) -> None:
    table = Table(title=f"Task {task.task_id} — {task.status.value}")
    table.add_column("#", justify="right")
    table.add_column("action")
    table.add_column("params")
    table.add_column("status")
    table.add_column("result/error")
    for step in task.steps:
        payload = step.result if step.status.value == "completed" else step.error
        table.add_row(
            str(step.id),
            step.action,
            json.dumps(step.params, default=str),
            step.status.value,
            json.dumps(payload, default=str) if payload is not None else "",
        )
    console.print(table)


@app.command()
def repl(agent: bool = True) -> None:
    """Start an interactive REPL.

    ``--agent/--no-agent`` toggles multi-turn agent mode (default on when
    Ollama is reachable).  In agent mode the REPL keeps a single
    conversation alive for the whole session so clarifying questions +
    episodic recall actually work.
    """
    jarvis = build_app()
    use_agent = agent and jarvis.agent is not None
    conversation_id: str | None = None
    mode_label = "agent" if use_agent else "classic"
    console.print(
        f"[bold green]JARVIS ready.[/] mode=[cyan]{mode_label}[/]  "
        "Type 'help' or 'quit'."
    )
    while True:
        try:
            text = console.input("[bold]jarvis>[/] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print()
            break
        if not text:
            continue
        if text in {"quit", "exit"}:
            break
        if text == "help":
            _print_help(jarvis)
            continue
        if text == "new":
            conversation_id = None
            console.print("[dim]started a new conversation[/]")
            continue
        if text.startswith("tasks"):
            _cmd_tasks(jarvis)
            continue
        if text.startswith("resume "):
            _cmd_resume(jarvis, text.removeprefix("resume ").strip())
            continue
        if text.startswith("confirm "):
            _cmd_resume(jarvis, text.removeprefix("confirm ").strip(), confirmed=True)
            continue

        if use_agent:
            result = asyncio.run(
                jarvis.handle_agent_turn(text, conversation_id=conversation_id)
            )
            conversation_id = result.conversation_id
        else:
            result = asyncio.run(jarvis.handle_utterance(text))
        _render_result(jarvis, result)


@app.command()
def once(text: str, agent: bool = False) -> None:
    """Interpret and execute a single utterance, then exit.

    Pass ``--agent`` to route through the agent controller instead of
    the classic intent parser.  Agent mode needs a running Ollama.
    """
    jarvis = build_app()
    if agent and jarvis.agent is not None:
        result = asyncio.run(jarvis.handle_agent_turn(text))
    else:
        result = asyncio.run(jarvis.handle_utterance(text))
    _render_result(jarvis, result)
    task = result.task
    if task is not None and task.status.value != "completed":
        sys.exit(1)


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8765) -> None:
    """Launch the FastAPI server."""
    import uvicorn

    from jarvis.interface.api import create_app

    uvicorn.run(create_app(), host=host, port=port)


def _print_help(jarvis: JarvisApp) -> None:
    console.print("[bold]Commands:[/]")
    console.print("  [cyan]help[/]               — show this message")
    console.print("  [cyan]new[/]                — start a fresh conversation (agent mode)")
    console.print("  [cyan]tasks[/]              — list saved tasks")
    console.print("  [cyan]resume <task_id>[/]   — resume a paused task")
    console.print("  [cyan]confirm <task_id>[/]  — resume a task, confirming a HIGH-tier step")
    console.print("  [cyan]quit[/] / [cyan]exit[/]        — leave the REPL")
    console.print()
    console.print("[bold]Allowed actions:[/]")
    for spec in jarvis.registry.all():
        console.print(
            f"  [green]{spec.name}[/] ({spec.permission.name}): "
            f"{spec.description}  params={list(spec.required_params)}"
        )


def _cmd_tasks(jarvis: JarvisApp) -> None:
    tasks = asyncio.run(jarvis.store.list_tasks())
    if not tasks:
        console.print("[yellow]no tasks[/]")
        return
    table = Table(title="Tasks")
    table.add_column("id")
    table.add_column("status")
    table.add_column("current")
    table.add_column("total")
    table.add_column("goal")
    for t in tasks:
        table.add_row(
            t.task_id,
            t.status.value,
            str(t.current_step),
            str(len(t.steps)),
            t.goal,
        )
    console.print(table)


def _cmd_resume(jarvis: JarvisApp, task_id: str, *, confirmed: bool = False) -> None:
    task = asyncio.run(jarvis.engine.resume(task_id, confirmed=confirmed))
    if task is None:
        console.print(f"[red]task not found: {task_id}[/]")
        return
    console.print("[bold cyan]intent[/]: resume")
    _render_task(task)


if __name__ == "__main__":
    app()
