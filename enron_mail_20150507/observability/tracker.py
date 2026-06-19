import logging
import os
import time
from contextlib import contextmanager
from pathlib import Path

from observability.context import (
    get_request_context,
    get_stage_metrics,
    merge_stage_metrics,
    numeric_metrics,
)

log = logging.getLogger("observability.tracker")

_mlflow = None
_ENABLED = None


def _is_disabled():
    val = os.getenv("MLFLOW_DISABLED", "0").strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    return False


def _default_tracking_uri():
    """Use an absolute path so MLflow UI and the API share one sqlite DB."""
    root = Path(__file__).resolve().parent.parent
    return f"sqlite:///{(root / 'mlflow.db').as_posix()}"


def _tracking_uri():
    return os.getenv("MLFLOW_TRACKING_URI", _default_tracking_uri())


def _experiment_name():
    return os.getenv("MLFLOW_EXPERIMENT", "ediscovery")


def _import_mlflow():
    global _mlflow, _ENABLED
    if _ENABLED is not None:
        return _mlflow
    if _is_disabled():
        _ENABLED = False
        log.info("MLflow tracking disabled via MLFLOW_DISABLED env var")
        return None
    try:
        import mlflow

        mlflow.set_tracking_uri(_tracking_uri())
        mlflow.set_experiment(_experiment_name())
        _mlflow = mlflow
        _ENABLED = True
        log.info("MLflow tracking enabled: uri=%s experiment=%s", _tracking_uri(), _experiment_name())
    except Exception as exc:
        _ENABLED = False
        log.warning("MLflow unavailable (%s) -- tracking disabled", exc)
    return _mlflow


class MLflowTracker:
    """Singleton tracker wrapping all MLflow operations with safe fallbacks."""

    def is_enabled(self):
        _import_mlflow()
        if _ENABLED:
            return True
        return False

    def _has_active_run(self):
        mlflow = _import_mlflow()
        if mlflow is None:
            return False
        try:
            if mlflow.active_run() is not None:
                return True
            return False
        except Exception:
            return False

    def _log_params(self, params):
        mlflow = _import_mlflow()
        if mlflow is None or not params:
            return
        try:
            safe = {}
            for key, value in params.items():
                safe[str(key)[:250]] = str(value)[:500]
            mlflow.log_params(safe)
        except Exception as exc:
            log.debug("log_params failed: %s", exc)

    def _log_metrics(self, metrics, step=None):
        mlflow = _import_mlflow()
        if mlflow is None or not metrics:
            return
        try:
            for key, value in metrics.items():
                if isinstance(value, bool):
                    continue
                if isinstance(value, int) or isinstance(value, float):
                    mlflow.log_metric(str(key)[:250], float(value), step=step)
        except Exception as exc:
            log.debug("log_metrics failed: %s", exc)

    def _set_tags(self, tags):
        mlflow = _import_mlflow()
        if mlflow is None or not tags:
            return
        try:
            for key, value in tags.items():
                mlflow.set_tag(str(key)[:250], str(value)[:500])
        except Exception as exc:
            log.debug("set_tags failed: %s", exc)

    def _log_artifact(self, path):
        mlflow = _import_mlflow()
        if mlflow is None:
            return
        try:
            mlflow.log_artifact(path)
        except Exception as exc:
            log.debug("log_artifact failed: %s", exc)

    @contextmanager
    def start_run(
        self,
        run_name,
        run_type="pipeline",
        nested=False,
        params=None,
        tags=None,
    ):
        """Start a top-level or nested MLflow run."""
        mlflow = _import_mlflow()
        metrics = {}
        start_time = time.perf_counter()

        run_tags = {"run_type": run_type}
        ctx = get_request_context()
        if ctx:
            run_tags["request_id"] = ctx.request_id
            if ctx.case_id:
                run_tags["case_id"] = ctx.case_id
        if tags:
            run_tags.update(tags)

        if mlflow is not None:
            try:
                try:
                    active = mlflow.active_run()
                except Exception:
                    active = None
                if active is not None:
                    if nested:
                        pass
                    else:
                        try:
                            mlflow.end_run()
                        except Exception:
                            pass
                with mlflow.start_run(run_name=run_name, nested=nested, tags=run_tags):
                    if params:
                        self._log_params(params)
                    try:
                        yield metrics
                    except Exception:
                        self._set_tags({"status": "failed"})
                        raise
                    finally:
                        end_time = time.perf_counter()
                        duration = round(end_time - start_time, 4)
                        metrics["duration_sec"] = duration
                        self._log_metrics(numeric_metrics(metrics))
                        merge_stage_metrics(numeric_metrics(metrics))
                return
            except Exception as exc:
                exc_name = str(type(exc).__name__).lower()
                if "yield" not in exc_name:
                    log.debug("MLflow start_run failed: %s", exc)
                raise

        try:
            yield metrics
        finally:
            end_time = time.perf_counter()
            metrics["duration_sec"] = round(end_time - start_time, 4)
            merge_stage_metrics(numeric_metrics(metrics))

    @contextmanager
    def api_run(self, api_name, method="", path="", params=None):
        """Create a parent MLflow run for an API request."""
        ctx = get_request_context()
        run_tags = {"api_name": api_name, "http_method": method, "http_path": path}
        if ctx:
            run_tags["request_id"] = ctx.request_id
        with self.start_run(
            "api_" + api_name,
            run_type="api",
            nested=False,
            params=params,
            tags=run_tags,
        ) as metrics:
            yield metrics

    @contextmanager
    def stage(self, name, run_type="pipeline", params=None):
        """Track a pipeline stage as a nested MLflow run."""
        with self.start_run(name, run_type=run_type, nested=True, params=params) as metrics:
            yield metrics

    @contextmanager
    def llm_call(self, model_name, provider="unknown", params=None):
        """Track an LLM inference call."""
        call_params = {"model_name": model_name, "provider": provider}
        if params:
            call_params.update(params)
        stage_name = "llm_" + provider + "_" + model_name
        with self.stage(stage_name, run_type="llm", params=call_params) as metrics:
            yield metrics

    @contextmanager
    def database_op(self, operation, backend="postgresql", params=None):
        """Track a database operation."""
        op_params = {"operation": operation, "backend": backend}
        if params:
            op_params.update(params)
        stage_name = "db_" + operation
        with self.stage(stage_name, run_type="database", params=op_params) as metrics:
            yield metrics

    def log_llm_usage(
        self,
        model_name,
        provider="unknown",
        prompt_tokens=0,
        completion_tokens=0,
        inference_time_sec=0.0,
    ):
        """Log LLM token usage and timing as metrics on the active run."""
        total_tokens = prompt_tokens + completion_tokens
        metrics = {
            "prompt_tokens": float(prompt_tokens),
            "completion_tokens": float(completion_tokens),
            "total_tokens": float(total_tokens),
            "inference_time_sec": inference_time_sec,
        }
        tags = {"model_name": model_name, "provider": provider}
        self._log_metrics(metrics)
        self._set_tags(tags)
        merge_stage_metrics(metrics)


_TRACKER = None


def get_tracker():
    """Return the singleton MLflowTracker instance."""
    global _TRACKER
    if _TRACKER is None:
        _TRACKER = MLflowTracker()
    return _TRACKER
