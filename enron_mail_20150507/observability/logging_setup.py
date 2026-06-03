"""Structured logging for the platform (timestamp, module, request_id, case_id)."""

from __future__ import annotations

import logging
import os
from logging import LogRecord

from observability.tracing import get_request_context

DEFAULT_FORMAT = (
    "%(asctime)s | %(name)s | %(levelname)s | %(message)s"
    "| request_id=%(request_id)s case_id=%(case_id)s"
)


class RequestContextFilter(logging.Filter):
    def filter(self, record: LogRecord) -> bool:
        ctx = get_request_context()
        record.request_id = getattr(record, "request_id", None) or (ctx.request_id if ctx else "-")
        record.case_id = getattr(record, "case_id", None) or (ctx.case_id if ctx and ctx.case_id else "-")
        return True


def configure_logging(level: str | None = None) -> None:
    """Idempotent root logger setup for API and workers."""
    lvl = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    root = logging.getLogger()
    if getattr(root, "_platform_logging_configured", False):
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(DEFAULT_FORMAT, datefmt="%Y-%m-%d %H:%M:%S"))
    handler.addFilter(RequestContextFilter())
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(getattr(logging, lvl, logging.INFO))
    root._platform_logging_configured = True  # type: ignore[attr-defined]
