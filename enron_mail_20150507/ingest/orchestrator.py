
from __future__ import annotations

import logging
import os
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from database import get_connection, init_schema, table_counts  # noqa: E402
from data_extraction.combine import combine_unified_messages  # noqa: E402
from ingest.id_allocator import IdAllocator  # noqa: E402
from ingest.runs import new_run_id, record_ingest_stage  # noqa: E402
from ingest.triage_runner import run_triage_for_upload  # noqa: E402
from observability.metrics import numeric_metrics  # noqa: E402
from observability.mlflow_manager import get_manager  # noqa: E402
from observability.tracing import merge_stage_metrics  # noqa: E402
from schema.message_table import (  # noqa: E402
    INSERT_SQL,
    ensure_message_table,
    rows_from_dataframe,
    validate_insert_schema,
)
import psycopg2.extras  # noqa: E402

log = logging.getLogger(__name__)


def _env_bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


@contextmanager
def _ingest_stage(stage: str, ingest_run_id: str, **params: Any) -> Iterator[dict[str, Any]]:
    """MLflow nested stage + pipeline_runs row."""
    mgr = get_manager()
    with mgr.stage(stage, run_type="ingestion", params={"ingest_run_id": ingest_run_id, **params}) as metrics:
        try:
            yield metrics
            record_ingest_stage(ingest_run_id, stage, metrics=dict(metrics))
        except Exception as exc:
            record_ingest_stage(ingest_run_id, stage, status="failed", metrics={"error": str(exc)})
            raise


def _message_ids_from_df(df: pd.DataFrame) -> list[str]:
    if df is None or df.empty:
        return []
    return [
        str(m).strip()
        for m in df["message_id"].tolist()
        if m is not None and str(m).strip() and str(m).strip().lower() not in ("nan", "none")
    ]


def _upsert_message_table(conn, df: pd.DataFrame) -> int:
    if df.empty:
        return 0
    if "source" in df.columns:
        is_chat = df["source"].astype(str).str.lower() == "chat"
        rows = []
        if (~is_chat).any():
            rows.extend(rows_from_dataframe(df[~is_chat], source="email"))
        if is_chat.any():
            rows.extend(rows_from_dataframe(df[is_chat], source="chat"))
    else:
        rows = rows_from_dataframe(df, source="email")
    if not rows:
        return 0
    missing = validate_insert_schema(conn)
    if missing:
        raise RuntimeError(f"message_table missing columns: {missing}")
    with conn.cursor() as cur:
        psycopg2.extras.execute_batch(cur, INSERT_SQL, rows, page_size=500)
    conn.commit()
    return len(rows)


def run_full_ingest(
    *,
    email_df: Optional[pd.DataFrame] = None,
    chat_df: Optional[pd.DataFrame] = None,
    run_id: Optional[str] = None,
    limit: Optional[int] = None,
    input_label: str = "ingest",
) -> dict[str, Any]:
    ingest_run_id = run_id or new_run_id()
    started_at = datetime.now(timezone.utc).isoformat()
    stages: dict[str, Any] = {}
    errors: list[str] = []

    if email_df is not None and limit:
        email_df = email_df.head(limit)

    conn = get_connection()
    try:
        with _ingest_stage("file_validation", ingest_run_id, input=input_label) as m:
            init_schema(conn)
            ensure_message_table(conn)
            alloc = IdAllocator.from_connection(conn)
            m["allocator_msg"] = float(alloc.msg)
            log.info("ID allocator: MSG from %s, THR from %s, P from %s", alloc.msg, alloc.thr, alloc.participant)

        with _ingest_stage("parsing", ingest_run_id) as m:
            unified = combine_unified_messages(email_df, chat_df, alloc)
            if "source" not in unified.columns:
                unified["source"] = "email"
            else:
                unified["source"] = unified["source"].fillna("email")
            message_ids = _message_ids_from_df(unified)
            m["rows"] = float(len(unified))
            m["messages_processed"] = float(len(message_ids))
            stages["combine"] = {"rows": len(unified), "message_ids": len(message_ids)}

        with _ingest_stage("message_table_insert", ingest_run_id) as m:
            n_mt = _upsert_message_table(conn, unified)
            m["rows_upserted"] = float(n_mt)
            m["records_processed"] = float(n_mt)
            stages["message_table"] = {"rows_upserted": n_mt}
            record_ingest_stage(ingest_run_id, "message_table", metrics={"message_ids": message_ids, "rows_upserted": n_mt})

        with _ingest_stage("thread_building", ingest_run_id) as m:
            from table_generation import generate_tables_from_df
            from ingest.db_load import (
                load_message_participants_df,
                load_participants_df,
                load_threads_df,
            )

            threads_df, participants_df, mp_df = generate_tables_from_df(
                unified,
                participant_id_start=alloc.participant,
                verbose=False,
            )
            counts = {
                "participants": load_participants_df(conn, participants_df),
                "threads": load_threads_df(conn, threads_df),
                "message_participants": load_message_participants_df(conn, mp_df),
            }
            m.update({k: float(v) for k, v in counts.items()})
            m["threads_processed"] = float(counts.get("threads", 0))
            stages["table_generation"] = counts
            record_ingest_stage(ingest_run_id, "table_generation", metrics=counts)

        with _ingest_stage("cleaning", ingest_run_id) as m:
            import importlib.util

            _spec = importlib.util.spec_from_file_location(
                "platform_effective_body", str(ROOT / "effective_body.py")
            )
            _eff_mod = importlib.util.module_from_spec(_spec)
            assert _spec.loader is not None
            _spec.loader.exec_module(_eff_mod)
            eff_df = _eff_mod.build_effective_body_from_dataframe(unified, drop_empty=False)
            m["rows"] = float(len(eff_df))
            stages["effective_body"] = {"rows": len(eff_df)}

        with _ingest_stage("messages_insert", ingest_run_id) as m:
            from ingest.db_load import build_sender_map_from_mp, load_messages_df

            sender_map = build_sender_map_from_mp(mp_df)
            try:
                n_msg = load_messages_df(conn, eff_df, sender_map)
                m["rows_upserted"] = float(n_msg)
                stages["messages"] = {"rows_upserted": n_msg}
                record_ingest_stage(ingest_run_id, "messages", metrics={"rows_upserted": n_msg})
            except Exception as exc:
                errors.append(f"messages: {exc}")
                log.warning("messages load: %s", exc)

        if _env_bool("RUN_TRIAGE", True):
            with _ingest_stage("triage", ingest_run_id) as m:
                triage_stats = run_triage_for_upload(
                    conn,
                    eff_df,
                    message_ids,
                    skip_llm=_env_bool("SKIP_LLM_TRIAGE", False),
                )
                m.update({k: float(v) for k, v in triage_stats.items() if isinstance(v, (int, float))})
                m["total_triage_time"] = m.get("duration_sec", m.get("triage_duration_sec", 0))
                stages["triage"] = triage_stats
                record_ingest_stage(ingest_run_id, "triage", metrics=triage_stats)
        else:
            stages["triage"] = {"skipped": True}

        if _env_bool("RUN_ENTITY_EXTRACTION", False):
            with _ingest_stage("entity_extraction", ingest_run_id) as m:
                from entity_and_event_extraction.pipeline_helpers import IdGenerator
                from entity_and_event_extraction.run_pipeline import run_pipeline

                id_gen = IdGenerator()
                alloc.seed_entity_generator(id_gen)
                alloc.seed_event_generator(id_gen)
                out_dir = ROOT / "data" / "ingest_runs" / ingest_run_id
                out_dir.mkdir(parents=True, exist_ok=True)
                run_pipeline(
                    message_df=eff_df,
                    participants_df=participants_df,
                    message_participants_df=mp_df,
                    output_dir=out_dir,
                    persist_db=True,
                    write_csv=False,
                    generate_notes=False,
                    use_groq_events=_env_bool("RUN_ENTITY_GROQ", True),
                )
                m["output_dir"] = 1.0
                stages["entity_extraction"] = {"output_dir": str(out_dir)}
                record_ingest_stage(ingest_run_id, "entity_extraction", metrics={"output_dir": str(out_dir)})
            with _ingest_stage("event_extraction", ingest_run_id) as m:
                m["events_linked"] = 1.0
        else:
            stages["entity_extraction"] = {"skipped": True, "reason": "RUN_ENTITY_EXTRACTION not enabled"}

        with _ingest_stage("chunking", ingest_run_id) as m:
            m["skipped"] = 1.0 if not _env_bool("RUN_EMBED_ON_INGEST", False) else 0.0

        with _ingest_stage("embedding_generation", ingest_run_id) as m:
            m["skipped"] = 1.0 if not _env_bool("RUN_EMBED_ON_INGEST", False) else 0.0

        with _ingest_stage("neo4j_loader", ingest_run_id) as m:
            m["skipped"] = 1.0
            get_manager()._set_tags({"neo4j": "not_configured"})

        with _ingest_stage("final_commit", ingest_run_id) as m:
            db_counts = table_counts(conn)
            m["tables"] = float(len(db_counts))
            success = not errors
            result = {
                "success": success,
                "ingest_run_id": ingest_run_id,
                "started_at": started_at,
                "input_label": input_label,
                "message_ids": message_ids,
                "rows_normalized": len(unified),
                "stages": stages,
                "errors": errors,
                "database_counts": db_counts,
            }
            record_ingest_stage(
                ingest_run_id,
                "ingest_complete",
                status="success" if success else "failed",
                metrics={"message_ids": message_ids, "rows": len(unified)},
            )
            merge_stage_metrics(numeric_metrics({"records_processed": len(unified), "messages_processed": len(message_ids)}))
            return result
    finally:
        conn.close()
