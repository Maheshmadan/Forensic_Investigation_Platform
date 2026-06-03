

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from database import db_cursor, ensure_pipeline_runs, get_connection

log = logging.getLogger(__name__)

INGEST_RUN_PARAM_KEY = "ingest_run_id"


def new_run_id() -> str:
    return str(uuid.uuid4())


def record_ingest_stage(
    run_id: str,
    stage: str,
    *,
    status: str = "success",
    params: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
    duration_sec: float | None = None,
) -> None:
    """Persist one ingest stage; metrics may include message_ids (list)."""
    payload_params = dict(params or {})
    payload_params[INGEST_RUN_PARAM_KEY] = run_id
    try:
        conn = get_connection()
        try:
            ensure_pipeline_runs(conn)
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO pipeline_runs (stage, status, params, metrics, duration_sec)
                    VALUES (%s, %s, %s::jsonb, %s::jsonb, %s)
                    """,
                    (
                        stage,
                        status,
                        json.dumps(payload_params, default=str),
                        json.dumps(metrics or {}, default=str),
                        duration_sec,
                    ),
                )
            conn.commit()
        finally:
            conn.close()
    except Exception as exc:
        log.debug("record_ingest_stage skipped: %s", exc)


def merge_run_metrics(run_id: str, extra: dict[str, Any]) -> None:
    if not extra:
        return
    try:
        conn = get_connection()
        try:
            ensure_pipeline_runs(conn)
            with db_cursor(conn) as cur:
                cur.execute(
                    """
                    SELECT run_id, metrics
                    FROM pipeline_runs
                    WHERE params->>%s = %s
                    ORDER BY run_id DESC
                    LIMIT 1
                    """,
                    (INGEST_RUN_PARAM_KEY, run_id),
                )
                row = cur.fetchone()
                if not row:
                    return
                existing = row["metrics"] or {}
                if isinstance(existing, str):
                    existing = json.loads(existing)
                merged = dict(existing)
                old_ids = list(merged.get("message_ids") or [])
                new_ids = list(extra.get("message_ids") or [])
                if new_ids:
                    seen = set(old_ids)
                    merged["message_ids"] = old_ids + [m for m in new_ids if m not in seen]
                for key, val in extra.items():
                    if key == "message_ids":
                        continue
                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                        merged[key] = int(merged.get(key, 0) or 0) + int(val)
                    else:
                        merged[key] = val
                cur.execute(
                    "UPDATE pipeline_runs SET metrics = %s::jsonb WHERE run_id = %s",
                    (json.dumps(merged, default=str), row["run_id"]),
                )
            conn.commit()
        finally:
            conn.close()
    except Exception as exc:
        log.debug("merge_run_metrics skipped: %s", exc)


def get_message_ids_for_run(run_id: str) -> list[str]:
    conn = get_connection()
    try:
        ensure_pipeline_runs(conn)
        ids: list[str] = []
        seen: set[str] = set()
        with db_cursor(conn) as cur:
            cur.execute(
                """
                SELECT metrics
                FROM pipeline_runs
                WHERE params->>%s = %s
                ORDER BY run_id
                """,
                (INGEST_RUN_PARAM_KEY, run_id),
            )
            for row in cur.fetchall():
                metrics = row["metrics"] or {}
                if isinstance(metrics, str):
                    metrics = json.loads(metrics)
                for mid in metrics.get("message_ids") or []:
                    s = str(mid).strip()
                    if s and s not in seen:
                        seen.add(s)
                        ids.append(s)
        return ids
    finally:
        conn.close()


def get_ingest_run_meta(run_id: str) -> dict[str, Any] | None:
    conn = get_connection()
    try:
        ensure_pipeline_runs(conn)
        with db_cursor(conn) as cur:
            cur.execute(
                """
                SELECT run_id, stage, status, params, metrics, duration_sec, started_at
                FROM pipeline_runs
                WHERE params->>%s = %s
                ORDER BY run_id
                """,
                (INGEST_RUN_PARAM_KEY, run_id),
            )
            rows = [dict(r) for r in cur.fetchall()]
        if not rows:
            return None
        started = min(
            (r["started_at"] for r in rows if r.get("started_at")),
            default=None,
        )
        return {
            "ingest_run_id": run_id,
            "stages": [
                {
                    "pipeline_run_id": r["run_id"],
                    "stage": r["stage"],
                    "status": r["status"],
                    "started_at": r["started_at"].isoformat() if r.get("started_at") else None,
                    "duration_sec": r.get("duration_sec"),
                }
                for r in rows
            ],
            "message_ids": get_message_ids_for_run(run_id),
            "started_at": started.isoformat() if started else None,
        }
    finally:
        conn.close()


def resolve_run_id(run_id: Optional[str] = None, header_run_id: Optional[str] = None) -> str:
    rid = (run_id or header_run_id or "").strip()
    return rid or new_run_id()
