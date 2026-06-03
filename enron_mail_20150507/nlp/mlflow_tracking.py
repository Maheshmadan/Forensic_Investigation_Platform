"""Backward-compatible MLflow helpers — delegates to observability package."""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Any, Iterator

from observability.metrics import numeric_metrics
from observability.mlflow_manager import get_manager

MLFLOW_URI = __import__("os").getenv("MLFLOW_TRACKING_URI", "sqlite:///./mlflow.db")
MLFLOW_EXPERIMENT = __import__("os").getenv("MLFLOW_EXPERIMENT", "ediscovery")
MLFLOW_DISABLED = __import__("os").getenv("MLFLOW_DISABLED", "0").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)


def _disabled() -> bool:
    return __import__("os").getenv("MLFLOW_DISABLED", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


@contextmanager
def mlflow_run(run_name: str, run_type: str = "pipeline") -> Iterator[Any]:
    mgr = get_manager()
    with mgr.stage(run_name, run_type=run_type):
        yield mgr


def log_params(params: dict[str, Any]) -> None:
    get_manager()._log_params(params)


def log_metrics(metrics: dict[str, float]) -> None:
    get_manager()._log_metrics(metrics)


def set_tags(tags: dict[str, Any]) -> None:
    get_manager()._set_tags(tags)


@contextmanager
def track_run(
    run_name: str,
    run_type: str = "pipeline",
    params: dict[str, Any] | None = None,
) -> Iterator[dict[str, Any]]:
    """Legacy wrapper: nested stage + pipeline_runs persistence."""
    metrics: dict[str, Any] = {}
    start = time.time()
    mgr = get_manager()
    with mgr.stage(run_name, run_type=run_type, params=params or {}) as m:
        status = "success"
        try:
            yield metrics
            metrics.update(m)
        except Exception:
            status = "failed"
            metrics["failed"] = 1
            raise
        finally:
            duration = round(time.time() - start, 3)
            metrics["duration_sec"] = duration
            m.update(metrics)
            try:
                from database import record_pipeline_run

                record_pipeline_run(
                    stage=run_name,
                    status=status,
                    params=params,
                    metrics=numeric_metrics(metrics),
                    duration_sec=duration,
                )
            except Exception:
                pass
