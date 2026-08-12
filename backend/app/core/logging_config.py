from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


def configure_logging(log_directory: str | Path = "logs") -> None:
    folder = Path(log_directory).resolve()
    folder.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )

    root = logging.getLogger()
    root.setLevel(logging.INFO)

    if not any(isinstance(h, RotatingFileHandler) for h in root.handlers):
        backend = RotatingFileHandler(
            folder / "backend.log",
            maxBytes=10 * 1024 * 1024,
            backupCount=5,
            encoding="utf-8",
        )
        backend.setFormatter(formatter)
        root.addHandler(backend)

        console = logging.StreamHandler()
        console.setFormatter(formatter)
        root.addHandler(console)

    for name in ("source", "recognition", "database", "api", "errors"):
        logger = logging.getLogger(f"vehiclevision.{name}")
        logger.setLevel(logging.INFO)
        if not logger.handlers:
            handler = RotatingFileHandler(
                folder / f"{name}.log",
                maxBytes=10 * 1024 * 1024,
                backupCount=5,
                encoding="utf-8",
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            logger.propagate = False
