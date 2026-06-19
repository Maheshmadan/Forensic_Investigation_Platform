
import json
import logging
import uuid
from datetime import datetime, timezone

from utils.database import db_cursor, ensure_pipeline_runs, get_connection

log = logging.getLogger(__name__)

INGEST_RUN_PARAM_KEY = "ingest_run_id"


def new_run_id():
    return str(uuid.uuid4())


def register_ingest_run(run_id=None, source="unknown", input_label=None):
    """Create or confirm an ingest run id and persist it before processing starts."""
    rid = (run_id or "").strip() or new_run_id()
    record_ingest_stage(
        rid,
        "ingest_started",
        params={"source": source, "input": input_label or ""},
        metrics={"started_at": datetime.now(timezone.utc).isoformat()},
    )
    return rid


def attach_message_ids(run_id, message_ids):
    """Link uploaded message ids to an ingest run for per-upload triage stats."""
    if not run_id or not message_ids:
        return
    record_ingest_stage(
        run_id,
        "message_registry",
        metrics={
            "message_ids": list(message_ids),
            "message_count": len(message_ids),
        },
    )


def record_ingest_stage(
    run_id,
    stage,
    status="success",
    params=None,
    metrics=None,
    duration_sec=None,
):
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
        log.warning("record_ingest_stage failed (stage=%s run=%s): %s", stage, run_id, exc)


def merge_run_metrics(run_id, extra):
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
                    combined_ids = list(old_ids)
                    for mid in new_ids:
                        if mid not in seen:
                            seen.add(mid)
                            combined_ids.append(mid)
                    merged["message_ids"] = combined_ids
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
        log.warning("merge_run_metrics failed (run=%s): %s", run_id, exc)


def get_message_ids_for_run(run_id):
    conn = get_connection()
    try:
        ensure_pipeline_runs(conn)
        ids = []
        seen = set()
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


def get_ingest_run_meta(run_id):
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
            rows = []
            for r in cur.fetchall():
                rows.append(dict(r))
        if not rows:
            return None
        started = None
        for r in rows:
            if r.get("started_at"):
                if started is None or r["started_at"] < started:
                    started = r["started_at"]
        stage_list = []
        for r in rows:
            started_at = None
            if r.get("started_at"):
                started_at = r["started_at"].isoformat()
            stage_list.append(
                {
                    "pipeline_run_id": r["run_id"],
                    "stage": r["stage"],
                    "status": r["status"],
                    "started_at": started_at,
                    "duration_sec": r.get("duration_sec"),
                }
            )
        started_iso = None
        if started:
            started_iso = started.isoformat()
        return {
            "ingest_run_id": run_id,
            "stages": stage_list,
            "message_ids": get_message_ids_for_run(run_id),
            "started_at": started_iso,
        }
    finally:
        conn.close()


def resolve_run_id(run_id=None, header_run_id=None):
    rid = (run_id or header_run_id or "").strip()
    if rid:
        return rid
    return new_run_id()
