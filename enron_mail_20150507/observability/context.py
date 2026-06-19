"""Request-scoped context for end-to-end tracing via contextvars."""

import uuid
from contextvars import ContextVar

_request_ctx = ContextVar("_request_ctx", default=None)
_stage_metrics = ContextVar("_stage_metrics", default={})


class RequestContext:
    def __init__(self, request_id, method="", path="", case_id=None, user_id=None, tags=None):
        self.request_id = request_id
        self.method = method
        self.path = path
        self.case_id = case_id
        self.user_id = user_id
        if tags is None:
            self.tags = {}
        else:
            self.tags = tags


def new_request_id():
    result = str(uuid.uuid4())
    return result


def set_request_context(ctx):
    _request_ctx.set(ctx)


def get_request_context():
    return _request_ctx.get()


def clear_request_context():
    _request_ctx.set(None)
    _stage_metrics.set({})


def merge_stage_metrics(metrics):
    current = _stage_metrics.get()
    if current is _stage_metrics.get():
        current = dict(current)
        _stage_metrics.set(current)
    current.update(metrics)


def get_stage_metrics():
    data = _stage_metrics.get()
    return dict(data)


def numeric_metrics(data):
    """Extract only int/float values from a dict -- safe for MLflow log_metrics."""
    if not data:
        return {}
    result = {}
    for key, value in data.items():
        if isinstance(value, bool):
            continue
        if isinstance(value, int) or isinstance(value, float):
            result[str(key)] = float(value)
    return result
