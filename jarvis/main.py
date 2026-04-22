"""Entry point for ``python -m jarvis`` and the ``jarvis`` console script."""
from __future__ import annotations

from jarvis.config import CONFIG
from jarvis.interface.cli import app as cli_app
from jarvis.safety import configure_logging


def main() -> None:
    configure_logging(CONFIG.log_dir)
    cli_app()


if __name__ == "__main__":
    main()
