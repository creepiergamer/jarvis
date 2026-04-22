# JARVIS

A **JARVIS-style local AI assistant** built as a **controlled execution system**, not a free-form agent.

> The system becomes powerful NOT by giving AI freedom, but by controlling execution perfectly.

## Core principles

1. The AI never acts unless explicitly triggered.
2. The AI only executes allowed commands from a strict whitelist.
3. Complex requests are broken into **structured, persistent multi-step tasks**.
4. Long-running tasks are persisted and resumed across restarts.

## Architecture

Six independent layers:

| Layer             | Module                        | Responsibility                                              |
| ----------------- | ----------------------------- | ----------------------------------------------------------- |
| Input             | `jarvis.interface.cli` / `.api` | REPL, HTTP, (voice is a future stub)                       |
| Intelligence      | `jarvis.brain`                | Natural language → structured `Intent` JSON                 |
| Task Engine       | `jarvis.tasks`                | Multi-step plan execution with persistence and resumability |
| Command Executor  | `jarvis.commands`             | Strict whitelist, permission tiers, timeouts                |
| Memory            | `jarvis.memory`               | JSON-backed tasks / history / preferences                   |
| Output            | `jarvis.interface`            | Rich console + JSON HTTP responses                          |

Plus a `jarvis.scheduler` for delayed/recurring tasks and `jarvis.safety` for logging.

```
user utterance
     │
     ▼
Intelligence (Ollama → fallback: rule parser)
     │   Intent(JSON) referencing whitelisted actions only
     ▼
Task Engine  ◄───── MemoryStore (tasks.json, history.json, preferences.json)
     │
     ▼
Command Executor  (whitelist, permissions, timeout)
     │
     ▼
Built-in command (open_app, read_file, write_file, …)
```

## Safety model

- **Whitelist-only execution.** The AI cannot invoke any behaviour not registered in `CommandRegistry`.
- **No free-form shell.** The closest thing is `run_script`, and it only runs scripts whose absolute paths are pre-registered in `preferences.allowed_scripts`.
- **Permission tiers** (`LOW`, `MEDIUM`, `HIGH`). HIGH-tier commands pause the task in `AWAITING_CONFIRMATION` until the user explicitly resumes with `confirmed=True`.
- **Path sandboxing.** File operations are resolved under `$HOME` and reject `..`/symlink escapes.
- **Timeouts.** Every command runs under an `asyncio.wait_for` wrapper.
- **Atomic persistence.** Tasks, history, and preferences are written via temp-file + `os.replace`, and corrupt JSON files are rotated aside on read rather than crashing the process.

## Install

```bash
git clone https://github.com/creepiergamer/jarvis.git
cd jarvis
python -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
```

## Run

### Interactive REPL

```bash
jarvis repl
```

```
jarvis> open chrome and wait 1s and echo done
intent: multi_step_task
Task <id> — completed
```

### Single-shot

```bash
jarvis once "echo hello"
```

### HTTP server

```bash
jarvis serve --host 127.0.0.1 --port 8765
```

Endpoints:

| Method | Path                       | Purpose                                   |
| ------ | -------------------------- | ----------------------------------------- |
| GET    | `/health`                  | Status + allowed commands                 |
| GET    | `/commands`                | Full command registry                     |
| POST   | `/utterance`               | Interpret + execute (or chat on unknown)  |
| POST   | `/agent`                   | One multi-turn agent step (reply / clarify / act / recall) |
| GET    | `/conversations`           | List recent conversations                 |
| GET    | `/conversations/{id}`      | Fetch a conversation transcript           |
| DELETE | `/conversations/{id}`      | Delete a conversation                     |
| GET    | `/episodes?day=YYYY-MM-DD` | Episodic memory (supports `?q=keyword`, `?days=N`, `?start&end`) |
| POST   | `/chat`                    | Plain-text conversational reply (no execution) |
| GET    | `/chat`                    | Recent chat history                       |
| DELETE | `/chat`                    | Clear chat history                        |
| GET    | `/tasks`                   | List saved tasks                          |
| GET    | `/tasks/{id}`              | Inspect task                              |
| POST   | `/tasks/{id}/resume`       | Resume a paused task (`{ "confirmed": true }` for HIGH-tier steps) |
| POST   | `/tasks/{id}/cancel`       | Cancel a task                             |
| GET    | `/history`                 | Recent execution log                      |
| POST   | `/schedule`                | Schedule a task (`once`/`hourly`/`daily`/`weekly`) |
| GET    | `/schedule`                | List scheduled jobs                       |
| DELETE | `/schedule/{job_id}`       | Cancel a scheduled job                    |

## Built-in commands

| Name          | Tier   | Required params            | Notes                                           |
| ------------- | ------ | -------------------------- | ----------------------------------------------- |
| `echo`        | LOW    | `text`                     | Returns input                                   |
| `wait`        | LOW    | `seconds`                  | Capped at 60s                                   |
| `open_app`    | LOW    | `target`                   | Must resolve via `shutil.which`                 |
| `close_app`   | MEDIUM | `pid`                      | SIGTERM                                         |
| `read_file`   | LOW    | `path`                     | Sandboxed to `$HOME`, 1 MiB cap                 |
| `write_file`  | MEDIUM | `path`                     | Sandboxed to `$HOME`                            |
| `list_dir`    | LOW    | —                          | Sandboxed to `$HOME`                            |
| `search_file` | LOW    | `pattern`                  | Glob under a dir                                |
| `run_script`  | HIGH   | `script`                   | Must be in `preferences.allowed_scripts`        |
| `open_url`    | LOW    | `url`                      | Launches http(s) URL in default browser         |
| `search_web`  | LOW    | `query`                    | Opens DuckDuckGo/Google/Bing results page       |
| `system_info` | LOW    | —                          | OS/Python info                                  |

Add your own by registering a `CommandSpec` on the registry — new actions are immediately usable by the brain and executor.

## Intelligence layer

The brain tries a local LLM (Ollama) first, then falls back to a deterministic rule parser. Neither path can produce actions outside the registry — invalid plans are downgraded to `intent="unknown"` before they reach the executor.

When an utterance is classified `unknown` (nothing to execute), JARVIS can optionally hold a **conversation** instead of saying "No executable steps". The `ChatService` calls Ollama with a persona prompt and a rolling window of recent exchanges, and renders the reply as plain text. Chat replies never trigger actions. Turn it off with `JARVIS_ENABLE_CHAT=0`.

## Agent mode

`jarvis repl` runs in agent mode by default when Ollama is reachable. The agent keeps a single `Conversation` alive for the session and, on each turn, picks one of four moves:

| Move       | Effect                                                                          |
| ---------- | ------------------------------------------------------------------------------- |
| `reply`    | Plain natural-language response                                                 |
| `clarify`  | Asks a follow-up question; the next turn answers it                             |
| `act`      | Creates + runs a whitelisted task via the TaskEngine (same safety model)        |
| `recall`   | Searches episodic memory (`data/memory/episodes/*.json`) and grounds the reply  |

Example:

```
jarvis> i want to read the news
jarvis: Sure. Which newspaper would you like?    ← clarify
jarvis> daily
jarvis: Opening The Daily now.                    ← act (open_url https://dailymail.co.uk)

# next day, new process:
jarvis> what did we do yesterday?
jarvis: Yesterday you opened The Daily.           ← recall
```

Episodes are dated and auto-persisted under `data/memory/episodes/<YYYY-MM-DD>.json`, so "yesterday" / "last week" style questions work across restarts.

**Safety is unchanged**: proposed actions are validated against the registry before execution, HIGH-tier steps still pause for `confirmed=true`, and anything the LLM invents that isn't in the whitelist falls back to a plain reply.

Toggles:
- `JARVIS_ENABLE_AGENT=0` — classic single-utterance mode only.
- `--no-agent` to `jarvis repl` — same effect, for one session.
- `JARVIS_USER_NAME=Rihan` — the agent will address you by name.

Enable / disable Ollama via `JARVIS_USE_OLLAMA=1|0`. The rule parser alone is enough for structured usage; try:

```
cmd: echo text="hello world"
cmd: wait seconds=2
open chrome and wait 1 and echo ready
```

## Configuration

Environment variables (all optional):

| Variable                   | Default                          | Purpose                                   |
| -------------------------- | -------------------------------- | ----------------------------------------- |
| `JARVIS_DATA_DIR`          | `./data/memory`                  | Where JSON state lives                    |
| `JARVIS_LOG_DIR`           | `./data/logs`                    | Rotating log output                       |
| `JARVIS_OLLAMA_URL`        | `http://localhost:11434`         | Ollama base URL                           |
| `JARVIS_OLLAMA_MODEL`      | `phi3`                           | Model tag                                 |
| `JARVIS_OLLAMA_TIMEOUT_S`  | `20`                             | LLM call timeout                          |
| `JARVIS_USE_OLLAMA`        | `true`                           | Disable to force rule-parser-only         |
| `JARVIS_ENABLE_CHAT`       | `true`                           | Reply conversationally when intent is unknown (requires Ollama) |
| `JARVIS_CHAT_WINDOW`       | `10`                             | Number of recent exchanges kept in chat context |
| `JARVIS_ENABLE_AGENT`      | `true`                           | Multi-turn agent mode (requires Ollama) |
| `JARVIS_AGENT_RECALL_DAYS` | `30`                             | How far back agent searches episodic memory |
| `JARVIS_USER_NAME`         | —                                | Addressed by the agent in replies ("Sir", etc.) |
| `JARVIS_STEP_TIMEOUT_S`    | `30`                             | Per-step execution ceiling                |
| `JARVIS_CONFIRM_THRESHOLD` | `0` (LOW)                        | Tiers above this require confirmation     |

## Testing

```bash
pytest
ruff check .
```

## Status of the 15-stage plan

| Stage | Status |
| ----- | ------ |
| 0. Core principle | codified as safety model |
| 1. Architecture | six-layer split implemented |
| 2. Environment setup | `pyproject.toml`, FastAPI, uvicorn, httpx |
| 3. Intelligence layer | Ollama + rule-based fallback, schema-validated |
| 4. Command executor | whitelist, required params, tiers, timeouts |
| 5. Task engine | multi-step, persistent, resumable, retries |
| 6. Memory | atomic JSON for tasks/history/preferences |
| 7. Scheduler | one-shot + hourly/daily/weekly |
| 8. Voice | not implemented (future; stubs only) |
| 9. Control (obedience) | no autonomy, explicit triggers, confirmation layer, permission tiers |
| 10. UI | terminal REPL + FastAPI (PyQt GUI is future work) |
| 11. Macros | `MacroStore` with save/list/delete/expand |
| 12. Safety / stability | logging, timeouts, retries, path sandboxing |
| 13. Performance | async throughout, cached registry, rule parser short-circuits LLM |
| 14. Final integration | `JarvisApp.handle_utterance` is the main loop |
| 15. Future expansion | vision, plugin system, smart indexing are intentional extension points |
