"""Reusable decorators for automatic MLflow tracking of stages, DB ops, and LLM calls."""

import functools
import logging

from observability.tracker import get_tracker

log = logging.getLogger("observability.decorators")


def track_stage(name, run_type="pipeline", capture_result=False):
    """Decorator that wraps a function in an MLflow nested stage run."""

    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            tracker = get_tracker()
            with tracker.stage(name, run_type=run_type) as metrics:
                result = fn(*args, **kwargs)
                if capture_result and isinstance(result, dict):
                    for key, value in result.items():
                        if isinstance(value, bool):
                            continue
                        if isinstance(value, int) or isinstance(value, float):
                            metrics[key] = float(value)
                return result

        return wrapper

    return decorator


def track_database(operation, backend="postgresql"):
    """Decorator that tracks a database operation as an MLflow nested run."""

    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            tracker = get_tracker()
            with tracker.database_op(operation, backend=backend) as metrics:
                result = fn(*args, **kwargs)
                if isinstance(result, int) or isinstance(result, float):
                    metrics["rows_affected"] = float(result)
                return result

        return wrapper

    return decorator


def track_llm(model_name, provider="unknown"):
    """Decorator that tracks an LLM call as an MLflow nested run."""

    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            tracker = get_tracker()
            with tracker.llm_call(model_name=model_name, provider=provider) as metrics:
                result = fn(*args, **kwargs)
                if isinstance(result, dict):
                    for key in ("prompt_tokens", "completion_tokens", "inference_time_sec"):
                        if key in result:
                            metrics[key] = float(result[key])
                return result

        return wrapper

    return decorator
