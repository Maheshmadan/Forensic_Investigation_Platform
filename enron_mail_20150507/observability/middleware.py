"""FastAPI middleware: one MLflow parent run per API request."""

from __future__ import annotations

import logging
import re
from typing import Callable

from starlette.requests import Request
from starlette.responses import Response

from observability.metrics import numeric_metrics
from observability.mlflow_manager import get_manager
from observability.tracing import RequestContext, clear_request_context, new_request_id, set_request_context

log = logging.getLogger(__name__)

_SKIP_PREFIXES = ("/docs", "/redoc", "/openapi.json")
_SKIP_EXACT = {"/health", "/favicon.ico"}

_CASE_PATH_RE = re.compile(r"/(?:cases|timeline)/([^/]+)")


def api_name_from_request(request: Request) -> str:
    route = request.scope.get("route")
    if route and getattr(route, "path", None):
        path = route.path.strip("/").replace("/", "_").replace("{", "").replace("}", "")
        return path or "root"
    return request.url.path.strip("/").replace("/", "_") or "root"


def extract_case_id(path: str) -> str | None:
    m = _CASE_PATH_RE.search(path)
    return m.group(1) if m else None


async def mlflow_api_middleware(request: Request, call_next: Callable) -> Response:
    path = request.url.path
    if path in _SKIP_EXACT or any(path.startswith(p) for p in _SKIP_PREFIXES):
        return await call_next(request)

    request_id = request.headers.get("X-Request-Id") or new_request_id()
    user_id = request.headers.get("X-User-Id")
    ingest_run_id = request.headers.get("X-Ingest-Run-Id")
    case_id = request.query_params.get("case_id") or extract_case_id(path)
    api_name = api_name_from_request(request)

    ctx = RequestContext(
        request_id=request_id,
        api_name=api_name,
        method=request.method,
        path=path,
        case_id=case_id,
        user_id=user_id,
        ingest_run_id=ingest_run_id,
    )
    set_request_context(ctx)

    mgr = get_manager()
    status_code = 500
    try:
        with mgr.api_run(
            api_name,
            request_id=request_id,
            method=request.method,
            path=path,
            case_id=case_id,
            user_id=user_id,
            params={"ingest_run_id": ingest_run_id} if ingest_run_id else None,
        ) as metrics:
            response = await call_next(request)
            status_code = response.status_code
            metrics["http_status_code"] = float(status_code)
            if status_code >= 400:
                mgr._set_tags({"status": "failed", "error_message": f"HTTP {status_code}"})
            return response
    except Exception as exc:
        log.exception("API request failed: %s %s", request.method, path)
        raise
    finally:
        clear_request_context()
