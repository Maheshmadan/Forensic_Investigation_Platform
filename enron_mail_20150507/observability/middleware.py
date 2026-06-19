"""Middleware for API request tracking."""

import logging
import time

from observability.context import (
    RequestContext,
    clear_request_context,
    new_request_id,
    set_request_context,
)
from observability.tracker import get_tracker

log = logging.getLogger("observability.middleware")


async def mlflow_api_middleware(request, call_next):
    # get or create request id from header
    request_id = request.headers.get("x-request-id")
    if not request_id:
        request_id = new_request_id()

    method = request.method
    route = request.scope.get("route")
    if route:
        path_str = route.path
    else:
        path_str = request.url.path

    api_name = path_str.strip("/").replace("/", "_")
    if not api_name:
        api_name = "root"

    case_id = request.query_params.get("case_id")
    user_id = request.headers.get("x-user-id")

    ctx = RequestContext(
        request_id=request_id,
        method=method,
        path=path_str,
        case_id=case_id,
        user_id=user_id,
    )
    set_request_context(ctx)

    tracker = get_tracker()
    start_time = time.perf_counter()
    status_code = 500

    try:
        query_string = str(request.url.query)
        if len(query_string) > 200:
            query_string = query_string[:200]

        with tracker.api_run(
            api_name,
            method=method,
            path=path_str,
            params={
                "request_id": request_id,
                "query_string": query_string,
            },
        ) as metrics:
            response = await call_next(request)
            status_code = response.status_code
            metrics["http_status_code"] = float(status_code)

            end_time = time.perf_counter()
            elapsed = round(end_time - start_time, 4)
            metrics["response_time_sec"] = elapsed

            if status_code >= 400:
                tracker._set_tags({"status": "failed", "error_type": f"HTTP_{status_code}"})
                metrics["api_error"] = 1.0
            else:
                tracker._set_tags({"status": "success"})
                metrics["api_success"] = 1.0

            return response
    except Exception as exc:
        error_msg = str(exc)
        if len(error_msg) > 500:
            error_msg = error_msg[:500]
        tracker._set_tags({"status": "exception", "error_message": error_msg})
        raise
    finally:
        clear_request_context()
