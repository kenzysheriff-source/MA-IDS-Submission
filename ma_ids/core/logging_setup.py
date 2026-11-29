"""
Structured logging for MA-IDS (Part R / Section 20 of the master spec).

Every log record carries: timestamp, level, component, agent, event,
message, experiment_id, data. This lets a reader reconstruct system
behaviour (dataset loading, training started, federated round started,
threat detected, ...) without reading source code, and lets logs be
ingested as JSON for later analysis.

Usage
-----
    from ma_ids.core.logging_setup import get_logger
    log = get_logger("datasets.nsl_kdd")
    log.info("dataset_loading", event="dataset_loading",
              data={"path": path, "rows": len(df)})

Failures must be explicit (Section 20): components should call
`log.error(...)` and then re-raise rather than silently continuing after a
critical failure.
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any, Optional

from ma_ids.config.settings import Settings, get_settings

_CONFIGURED = False


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "component": record.name,
            "agent": getattr(record, "agent", None),
            "event": getattr(record, "event", record.getMessage()),
            "message": record.getMessage(),
            "experiment_id": getattr(record, "experiment_id", None),
            "data": getattr(record, "data", None),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


class _PlainFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        event = getattr(record, "event", None)
        data = getattr(record, "data", None)
        base = f"{self.formatTime(record)} [{record.levelname}] {record.name} - {record.getMessage()}"
        if event:
            base += f" (event={event})"
        if data:
            base += f" data={data}"
        return base


class _ContextAdapter(logging.LoggerAdapter):
    """Allows log.info(msg, event=..., data=..., agent=..., experiment_id=...)."""

    def process(self, msg, kwargs):
        extra = kwargs.pop("extra", {}) or {}
        for key in ("event", "data", "agent", "experiment_id"):
            if key in kwargs:
                extra[key] = kwargs.pop(key)
        kwargs["extra"] = extra
        return msg, kwargs


def configure_logging(settings: Optional[Settings] = None) -> None:
    global _CONFIGURED
    settings = settings or get_settings()
    settings.ensure_runtime_dirs()

    root = logging.getLogger("ma_ids")
    root.setLevel(settings.logging.level.upper())
    root.handlers.clear()

    formatter: logging.Formatter = (
        _JsonFormatter() if settings.logging.json_format else _PlainFormatter()
    )

    stream_handler = logging.StreamHandler(stream=sys.stdout)
    stream_handler.setFormatter(formatter)
    root.addHandler(stream_handler)

    if settings.logging.log_to_file:
        log_path = f"{settings.paths.log_root.rstrip('/')}/ma_ids.log"
        file_handler = logging.FileHandler(log_path)
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)

    root.propagate = False
    _CONFIGURED = True


def get_logger(component: str) -> _ContextAdapter:
    if not _CONFIGURED:
        configure_logging()
    logger = logging.getLogger(f"ma_ids.{component}")
    return _ContextAdapter(logger, {})
