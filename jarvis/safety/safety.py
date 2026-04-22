"""Safety + stability utilities.

Right now this module only configures logging — timeout and retry
behaviour live inside the executor and task engine respectively.  As
the system grows, generic safety helpers (e.g. circuit breakers) belong
here.
"""
from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


def configure_logging(log_dir: Path, level: int = logging.INFO) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    # Avoid duplicate handlers when called multiple times (e.g. in tests).
    if getattr(root, "_jarvis_configured", False):
        return

    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s — %(message)s")

    file_handler = RotatingFileHandler(
        log_dir / "jarvis.log", maxBytes=1_048_576, backupCount=3
    )
    file_handler.setFormatter(fmt)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(fmt)

    root.setLevel(level)
    root.addHandler(file_handler)
    root.addHandler(stream_handler)
    root._jarvis_configured = True  # type: ignore[attr-defined]
