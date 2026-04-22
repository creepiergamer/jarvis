"""Runtime configuration for JARVIS.

Values can be overridden via environment variables prefixed with ``JARVIS_``.
The system reads this at import time; there is no dynamic reload.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_path(name: str, default: Path) -> Path:
    raw = os.environ.get(name)
    return Path(raw) if raw else default


@dataclass(frozen=True)
class Config:
    """Immutable application configuration."""

    data_dir: Path = field(
        default_factory=lambda: _env_path(
            "JARVIS_DATA_DIR", Path(__file__).resolve().parent.parent / "data" / "memory"
        )
    )
    log_dir: Path = field(
        default_factory=lambda: _env_path(
            "JARVIS_LOG_DIR", Path(__file__).resolve().parent.parent / "data" / "logs"
        )
    )
    ollama_url: str = field(
        default_factory=lambda: os.environ.get("JARVIS_OLLAMA_URL", "http://localhost:11434")
    )
    ollama_model: str = field(
        default_factory=lambda: os.environ.get("JARVIS_OLLAMA_MODEL", "phi3")
    )
    ollama_timeout_s: float = field(
        default_factory=lambda: float(os.environ.get("JARVIS_OLLAMA_TIMEOUT_S", "20"))
    )
    # If True, the intelligence layer tries Ollama first and falls back to
    # the deterministic parser on failure.  Defaults to True so the system
    # "just works" with or without a local model.
    use_ollama: bool = field(default_factory=lambda: _env_bool("JARVIS_USE_OLLAMA", True))
    # If True, when no executable intent is found the LLM is asked for a
    # plain-text reply so JARVIS can hold a conversation.  Chat replies
    # never trigger command execution — they are output-only.  Defaults
    # to True so natural-language chat works whenever Ollama does.
    enable_chat: bool = field(default_factory=lambda: _env_bool("JARVIS_ENABLE_CHAT", True))
    chat_window: int = field(
        default_factory=lambda: int(os.environ.get("JARVIS_CHAT_WINDOW", "10"))
    )
    # Agent mode: the LLM can also drive multi-turn conversations that
    # result in whitelisted actions, not just single-utterance classification.
    # Requires Ollama.  Safety model is preserved end-to-end.
    enable_agent: bool = field(default_factory=lambda: _env_bool("JARVIS_ENABLE_AGENT", True))
    agent_recall_days: int = field(
        default_factory=lambda: int(os.environ.get("JARVIS_AGENT_RECALL_DAYS", "30"))
    )
    user_name: str | None = field(
        default_factory=lambda: os.environ.get("JARVIS_USER_NAME") or None
    )
    # Global step execution timeout.  Individual commands may impose tighter limits.
    step_timeout_s: float = field(
        default_factory=lambda: float(os.environ.get("JARVIS_STEP_TIMEOUT_S", "30"))
    )
    # Maximum permission tier that can execute without explicit confirmation.
    # Tiers: LOW=0, MEDIUM=1, HIGH=2.  Anything above this requires confirmation.
    confirm_threshold: int = field(
        default_factory=lambda: int(os.environ.get("JARVIS_CONFIRM_THRESHOLD", "0"))
    )

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)


CONFIG = Config()
CONFIG.ensure_dirs()
