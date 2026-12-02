"""Structured stage logs for the agentic workflow."""

from __future__ import annotations

import logging
from pathlib import Path

from config import get_settings, resolve_path

_CONFIGURED = False


class StageFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        stage = getattr(record, "stage", "APP")
        return f"[{stage}] {record.getMessage()}"


def setup_logging() -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    settings = get_settings()
    level = getattr(logging, settings.log_level.upper(), logging.INFO)
    handler = logging.StreamHandler()
    handler.setFormatter(StageFormatter())
    root = logging.getLogger("novacart")
    root.handlers.clear()
    root.setLevel(level)
    root.addHandler(handler)
    root.propagate = False

    log_path = resolve_path(settings.log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(StageFormatter())
    root.addHandler(file_handler)

    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("chromadb").setLevel(logging.WARNING)
    logging.getLogger("uvicorn").setLevel(logging.INFO)
    _CONFIGURED = True


def stage_log(stage: str, message: str, level: int = logging.INFO) -> None:
    setup_logging()
    logging.getLogger("novacart").log(level, message, extra={"stage": stage})
