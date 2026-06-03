"""Request-scoped tracing context (contextvars)."""

from __future__ import annotations

import uuid
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional


@dataclass
class RequestContext:
    request_id: str
    api_name: str
    method: str = "GET"
    path: str = ""
    case_id: Optional[str] = None
    user_id: Optional[str] = None
    ingest_run_id: Optional[str] = None
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    extra: dict[str, Any] = field(default_factory=dict)


_request_ctx: ContextVar[Optional[RequestContext]] = ContextVar("obs_request_ctx", default=None)
_stage_metrics: ContextVar[dict[str, float]] = ContextVar("obs_stage_metrics", default={})


def new_request_id() -> str:
    return str(uuid.uuid4())


def set_request_context(ctx: RequestContext) -> None:
    _request_ctx.set(ctx)


def get_request_context() -> Optional[RequestContext]:
    return _request_ctx.get()


def clear_request_context() -> None:
    _request_ctx.set(None)
    _stage_metrics.set({})


def merge_stage_metrics(metrics: dict[str, float]) -> None:
    current = dict(_stage_metrics.get() or {})
    current.update(metrics)
    _stage_metrics.set(current)


def get_stage_metrics() -> dict[str, float]:
    return dict(_stage_metrics.get() or {})
