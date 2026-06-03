"""Decorators for automatic MLflow tracking."""

from __future__ import annotations

import functools
import inspect
from typing import Any, Callable, TypeVar

from observability.mlflow_manager import get_manager

F = TypeVar("F", bound=Callable[..., Any])


def track_run(
    run_name: str | None = None,
    run_type: str = "pipeline",
    *,
    param_keys: tuple[str, ...] | None = None,
) -> Callable[[F], F] | Any:
    """Decorator for top-level pipeline runs. Use get_manager().stage() as context manager for non-decorator use."""

    def decorator(fn: F) -> F:
        name = run_name or fn.__name__

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            params = _extract_params(fn, args, kwargs, param_keys)
            mgr = get_manager()
            metrics: dict[str, Any] = {}
            with mgr.stage(name, run_type=run_type, params=params) as m:
                result = fn(*args, **kwargs)
                if isinstance(result, dict):
                    m.update(numeric_from_result(result))
                metrics.update(m)
            return result

        return wrapper  # type: ignore[return-value]

    return decorator


def track_stage(
    stage_name: str | None = None,
    run_type: str = "stage",
) -> Callable[[F], F]:
    """Nested stage run around a function."""

    def decorator(fn: F) -> F:
        name = stage_name or fn.__name__

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            mgr = get_manager()
            with mgr.stage(name, run_type=run_type) as m:
                result = fn(*args, **kwargs)
                if isinstance(result, dict):
                    m.update(numeric_from_result(result))
                elif isinstance(result, int):
                    m["count"] = result
                return result

        return wrapper  # type: ignore[return-value]

    return decorator


def track_llm(model_name: str = "", provider: str = "") -> Callable[[F], F]:
    """Wrap LLM call functions."""

    def decorator(fn: F) -> F:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            mname = model_name or str(kwargs.get("model", "unknown"))
            prov = provider or str(kwargs.get("provider", "unknown"))
            mgr = get_manager()
            with mgr.llm_call(model_name=mname, provider=prov) as m:
                result = fn(*args, **kwargs)
                if isinstance(result, tuple) and len(result) >= 2:
                    text, usage = result[0], result[1]
                    if isinstance(usage, dict):
                        m.update(numeric_from_result(usage))
                    return text
                return result

        return wrapper  # type: ignore[return-value]

    return decorator


def track_database(
    operation: str | None = None,
    backend: str = "postgresql",
) -> Callable[[F], F]:
    """Wrap database load/query functions."""

    def decorator(fn: F) -> F:
        op = operation or fn.__name__

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            mgr = get_manager()
            with mgr.database_op(op, backend=backend) as m:
                result = fn(*args, **kwargs)
                if isinstance(result, dict):
                    m.update(numeric_from_result(result))
                elif isinstance(result, int):
                    m["rows"] = result
                return result

        return wrapper  # type: ignore[return-value]

    return decorator


def _extract_params(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    keys: tuple[str, ...] | None,
) -> dict[str, Any]:
    if keys:
        return {k: kwargs.get(k) for k in keys if k in kwargs}
    try:
        sig = inspect.signature(fn)
        bound = sig.bind_partial(*args, **kwargs)
        bound.apply_defaults()
        return {k: v for k, v in bound.arguments.items() if k not in ("self", "cls", "conn")}
    except Exception:
        return {}


def numeric_from_result(data: dict[str, Any]) -> dict[str, float]:
    from observability.metrics import numeric_metrics

    return numeric_metrics(data)
