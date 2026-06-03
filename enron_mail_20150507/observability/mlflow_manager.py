"""Central MLflow manager: parent API runs, nested stage runs, metrics and tags."""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator, Optional

from pathlib import Path

from observability.metrics import numeric_metrics
from observability.timing import Timer

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
from observability.tracing import (
    RequestContext,
    get_request_context,
    get_stage_metrics,
    merge_stage_metrics,
)

log = logging.getLogger(__name__)

from contextvars import ContextVar

_nest_depth: ContextVar[int] = ContextVar("mlflow_nest_depth", default=0)


def _mlflow_disabled() -> bool:
    return os.getenv("MLFLOW_DISABLED", "0").strip().lower() in ("1", "true", "yes", "on")


def _tracking_uri() -> str:
    explicit = os.getenv("MLFLOW_TRACKING_URI", "").strip()
    if explicit:
        return explicit
    db_file = (_PROJECT_ROOT / "mlflow.db").resolve()
    return "sqlite:///" + db_file.as_posix()


def _experiment() -> str:
    return os.getenv("MLFLOW_EXPERIMENT", "ediscovery")


def _import_mlflow():
    import mlflow

    mlflow.set_tracking_uri(_tracking_uri())
    mlflow.set_experiment(_experiment())
    return mlflow


class MLflowManager:
    """Singleton-style manager; safe no-op when MLflow is disabled or unavailable."""

    def is_enabled(self) -> bool:
        return not _mlflow_disabled()

    def _log_params(self, params: dict[str, Any]) -> None:
        if not params or _mlflow_disabled():
            return
        try:
            mlflow = _import_mlflow()
            safe = {k: str(v)[:500] for k, v in params.items() if v is not None}
            if safe:
                mlflow.log_params(safe)
        except Exception as exc:
            log.debug("mlflow log_params skipped: %s", exc)

    def _log_metrics(self, metrics: dict[str, Any]) -> None:
        nums = numeric_metrics(metrics)
        if not nums or _mlflow_disabled():
            return
        try:
            mlflow = _import_mlflow()
            for k, v in nums.items():
                mlflow.log_metric(k, float(v))
        except Exception as exc:
            log.debug("mlflow log_metrics skipped: %s", exc)

    def _set_tags(self, tags: dict[str, Any]) -> None:
        if not tags or _mlflow_disabled():
            return
        try:
            mlflow = _import_mlflow()
            for k, v in tags.items():
                if v is not None:
                    mlflow.set_tag(k, str(v)[:250])
        except Exception as exc:
            log.debug("mlflow set_tags skipped: %s", exc)

    @contextmanager
    def api_run(
        self,
        api_name: str,
        *,
        request_id: str,
        method: str = "GET",
        path: str = "",
        case_id: Optional[str] = None,
        user_id: Optional[str] = None,
        params: dict[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Parent run for an HTTP API request."""
        metrics: dict[str, Any] = {}
        started = datetime.now(timezone.utc)
        run_name = f"{api_name}_api_{started.strftime('%Y%m%d_%H%M%S')}_{request_id[:8]}"
        status = "success"
        error_message: Optional[str] = None
        active_run = None

        tags = {
            "api_name": api_name,
            "request_id": request_id,
            "http_method": method,
            "http_path": path,
            "status": status,
            "request_start_time": started.isoformat(),
        }
        if case_id:
            tags["case_id"] = case_id
        if user_id:
            tags["user_id"] = user_id
        ctx = get_request_context()
        if ctx and ctx.ingest_run_id:
            tags["ingest_run_id"] = ctx.ingest_run_id

        if self.is_enabled():
            try:
                mlflow = _import_mlflow()
                active_run = mlflow.start_run(run_name=run_name)
                active_run.__enter__()
                mlflow.set_tag("run_type", "api")
                self._set_tags(tags)
                self._log_params(params or {})
            except Exception as exc:
                log.warning(
                    "MLflow api_run start failed (tracking_uri=%s): %s",
                    _tracking_uri(),
                    exc,
                )
                active_run = None

        try:
            yield metrics
        except Exception as exc:
            status = "failed"
            error_message = str(exc)[:2000]
            metrics["failed"] = 1
            raise
        finally:
            ended = datetime.now(timezone.utc)
            duration = (ended - started).total_seconds()
            metrics["total_duration_seconds"] = round(duration, 6)
            metrics.update(get_stage_metrics())

            end_tags = {
                "status": status,
                "request_end_time": ended.isoformat(),
            }
            if error_message:
                end_tags["error_message"] = error_message

            self._log_metrics(metrics)
            self._set_tags(end_tags)

            if active_run is not None:
                try:
                    active_run.__exit__(None, None, None)
                except Exception as exc:
                    log.debug("mlflow api_run end: %s", exc)

            try:
                from database import record_pipeline_run

                record_pipeline_run(
                    stage=run_name,
                    status=status,
                    params={
                        "api_name": api_name,
                        "request_id": request_id,
                        "case_id": case_id,
                        "user_id": user_id,
                        **(params or {}),
                    },
                    metrics=metrics,
                    duration_sec=duration,
                )
            except Exception:
                pass

    @contextmanager
    def stage(
        self,
        stage_name: str,
        *,
        run_type: str = "stage",
        params: dict[str, Any] | None = None,
        tags: dict[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Nested child run for a pipeline stage."""
        metrics: dict[str, Any] = {}
        status = "success"
        active_run = None
        depth = _nest_depth.get()
        nested = depth > 0 or self._has_active_run()

        if self.is_enabled():
            try:
                mlflow = _import_mlflow()
                active_run = mlflow.start_run(run_name=stage_name, nested=nested)
                active_run.__enter__()
                _nest_depth.set(depth + 1)
                mlflow.set_tag("run_type", run_type)
                mlflow.set_tag("stage", stage_name)
                self._set_tags(tags or {})
                self._log_params(params or {})
            except Exception as exc:
                log.debug("MLflow stage %s start failed: %s", stage_name, exc)
                active_run = None

        with Timer(stage_name) as timer:
            try:
                yield metrics
            except Exception as exc:
                status = "failed"
                metrics["failed"] = 1
                self._set_tags({"status": "failed", "error_message": str(exc)[:2000]})
                raise
            finally:
                metrics[f"{stage_name}_duration_sec"] = timer.elapsed
                metrics["duration_sec"] = timer.elapsed
                merge_stage_metrics(numeric_metrics(metrics))
                self._log_metrics(metrics)
                self._set_tags({"status": status})
                if active_run is not None:
                    try:
                        _nest_depth.set(max(0, depth))
                        active_run.__exit__(None, None, None)
                    except Exception as exc:
                        log.debug("mlflow stage %s end: %s", stage_name, exc)

    @contextmanager
    def llm_call(
        self,
        *,
        model_name: str,
        provider: str,
        params: dict[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Nested run for a single LLM inference."""
        tags = {"model_name": model_name, "provider": provider}
        with self.stage(
            "llm_inference",
            run_type="llm",
            params=params,
            tags=tags,
        ) as metrics:
            yield metrics

    @contextmanager
    def database_op(
        self,
        operation: str,
        *,
        backend: str = "postgresql",
        params: dict[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Nested run for DB read/write."""
        with self.stage(
            f"db_{operation}",
            run_type="database",
            params={"backend": backend, **(params or {})},
            tags={"db_backend": backend, "db_operation": operation},
        ) as metrics:
            yield metrics

    def _has_active_run(self) -> bool:
        if _mlflow_disabled():
            return False
        try:
            mlflow = _import_mlflow()
            return mlflow.active_run() is not None
        except Exception:
            return False

    def log_llm_usage(
        self,
        *,
        model_name: str,
        provider: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        inference_time_sec: float = 0.0,
        cost_estimate: float = 0.0,
    ) -> None:
        self._log_metrics({
            "llm_inference_time": inference_time_sec,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "cost_estimate": cost_estimate,
        })
        self._set_tags({"model_name": model_name, "provider": provider})


_manager: Optional[MLflowManager] = None


def get_manager() -> MLflowManager:
    global _manager
    if _manager is None:
        _manager = MLflowManager()
    return _manager
