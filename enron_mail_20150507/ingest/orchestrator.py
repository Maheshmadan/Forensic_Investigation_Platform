
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.database import get_connection, init_schema, table_counts  # noqa: E402
from data_extraction.combine import combine_unified_messages  # noqa: E402
from ingest.id_allocator import IdAllocator  # noqa: E402
from ingest.runs import new_run_id, record_ingest_stage  # noqa: E402
from ingest.triage_runner import run_triage_for_upload  # noqa: E402
from database_setup import ensure_message_table  # noqa: E402
from observability.tracker import get_tracker  # noqa: E402
from observability.context import merge_stage_metrics, numeric_metrics  # noqa: E402
from utils.message_table import (  # noqa: E402
    INSERT_SQL,
    rows_from_dataframe,
    validate_insert_schema,
)
import psycopg2.extras  # noqa: E402

log = logging.getLogger(__name__)


def _env_bool(name, default=False):
    val = os.getenv(name, str(default)).strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    return False


def _message_ids_from_df(df):
    if df is None or df.empty:
        return []
    ids = []
    for m in df["message_id"].tolist():
        if m is None:
            continue
        s = str(m).strip()
        if not s:
            continue
        if s.lower() in ("nan", "none"):
            continue
        ids.append(s)
    return ids


def _upsert_message_table(conn, df):
    if df.empty:
        return 0
    rows = []
    if "source" in df.columns:
        is_chat = df["source"].astype(str).str.lower() == "chat"
        if (~is_chat).any():
            email_rows = rows_from_dataframe(df[~is_chat], source="email")
            for row in email_rows:
                rows.append(row)
        if is_chat.any():
            chat_rows = rows_from_dataframe(df[is_chat], source="chat")
            for row in chat_rows:
                rows.append(row)
    else:
        rows = rows_from_dataframe(df, source="email")
    if not rows:
        return 0
    missing = validate_insert_schema(conn)
    if missing:
        raise RuntimeError("message_table missing columns: " + str(missing))
    with conn.cursor() as cur:
        psycopg2.extras.execute_batch(cur, INSERT_SQL, rows, page_size=500)
    conn.commit()
    return len(rows)


def run_full_ingest(
    email_df=None,
    chat_df=None,
    run_id=None,
    limit=None,
    input_label="ingest",
):
    ingest_run_id = run_id or new_run_id()
    started_at = datetime.now(timezone.utc).isoformat()
    stages = {}
    errors = []

    if email_df is not None and limit:
        email_df = email_df.head(limit)

    conn = get_connection()
    tracker = get_tracker()
    try:
        with tracker.stage(
            "file_validation",
            run_type="ingestion",
            params={"ingest_run_id": ingest_run_id, "input": input_label},
        ) as m:
            try:
                init_schema(conn)
                ensure_message_table(conn)
                alloc = IdAllocator.from_connection(conn)
                m["allocator_msg"] = float(alloc.msg)
                log.info(
                    "ID allocator: MSG from %s, THR from %s, P from %s",
                    alloc.msg,
                    alloc.thr,
                    alloc.participant,
                )
                record_ingest_stage(ingest_run_id, "file_validation", metrics=dict(m))
            except Exception as exc:
                record_ingest_stage(
                    ingest_run_id,
                    "file_validation",
                    status="failed",
                    metrics={"error": str(exc)},
                )
                raise

        with tracker.stage("parsing", run_type="ingestion", params={"ingest_run_id": ingest_run_id}) as m:
            try:
                unified = combine_unified_messages(email_df, chat_df, alloc)
                if "source" not in unified.columns:
                    unified["source"] = "email"
                else:
                    unified["source"] = unified["source"].fillna("email")
                message_ids = _message_ids_from_df(unified)
                m["rows"] = float(len(unified))
                m["messages_processed"] = float(len(message_ids))
                stages["combine"] = {"rows": len(unified), "message_ids": len(message_ids)}
                record_ingest_stage(
                    ingest_run_id,
                    "parsing",
                    metrics={"message_ids": message_ids, **dict(m)},
                )
            except Exception as exc:
                record_ingest_stage(
                    ingest_run_id,
                    "parsing",
                    status="failed",
                    metrics={"error": str(exc)},
                )
                raise

        with tracker.stage("message_table_insert", run_type="ingestion", params={"ingest_run_id": ingest_run_id}) as m:
            try:
                n_mt = _upsert_message_table(conn, unified)
                m["rows_upserted"] = float(n_mt)
                m["records_processed"] = float(n_mt)
                stages["message_table"] = {"rows_upserted": n_mt}
                record_ingest_stage(
                    ingest_run_id,
                    "message_table",
                    metrics={"message_ids": message_ids, "rows_upserted": n_mt},
                )
                record_ingest_stage(ingest_run_id, "message_table_insert", metrics=dict(m))
            except Exception as exc:
                record_ingest_stage(
                    ingest_run_id,
                    "message_table_insert",
                    status="failed",
                    metrics={"error": str(exc)},
                )
                raise

        with tracker.stage("thread_building", run_type="ingestion", params={"ingest_run_id": ingest_run_id}) as m:
            try:
                from utils.table_generation import generate_tables_from_df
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
                for k, v in counts.items():
                    m[k] = float(v)
                m["threads_processed"] = float(counts.get("threads", 0))
                stages["table_generation"] = counts
                record_ingest_stage(ingest_run_id, "thread_building", metrics=dict(m))
            except Exception as exc:
                record_ingest_stage(
                    ingest_run_id,
                    "thread_building",
                    status="failed",
                    metrics={"error": str(exc)},
                )
                raise

        with tracker.stage("cleaning", run_type="ingestion", params={"ingest_run_id": ingest_run_id}) as m:
            try:
                from utils.effective_body import build_effective_body_from_dataframe

                eff_df = build_effective_body_from_dataframe(unified, drop_empty=False)
                m["rows"] = float(len(eff_df))
                stages["effective_body"] = {"rows": len(eff_df)}
                record_ingest_stage(ingest_run_id, "cleaning", metrics=dict(m))
            except Exception as exc:
                record_ingest_stage(
                    ingest_run_id,
                    "cleaning",
                    status="failed",
                    metrics={"error": str(exc)},
                )
                raise

        with tracker.stage("messages_insert", run_type="ingestion", params={"ingest_run_id": ingest_run_id}) as m:
            try:
                from ingest.db_load import build_sender_map_from_mp, load_messages_df

                sender_map = build_sender_map_from_mp(mp_df)
                try:
                    n_msg = load_messages_df(conn, eff_df, sender_map)
                    m["rows_upserted"] = float(n_msg)
                    stages["messages"] = {"rows_upserted": n_msg}
                    record_ingest_stage(ingest_run_id, "messages", metrics={"rows_upserted": n_msg})
                except Exception as exc:
                    errors.append("messages: " + str(exc))
                    log.warning("messages load: %s", exc)
                record_ingest_stage(ingest_run_id, "messages_insert", metrics=dict(m))
            except Exception as exc:
                record_ingest_stage(
                    ingest_run_id,
                    "messages_insert",
                    status="failed",
                    metrics={"error": str(exc)},
                )
                raise

        if _env_bool("RUN_TRIAGE", True):
            with tracker.stage("triage", run_type="ingestion", params={"ingest_run_id": ingest_run_id}) as m:
                try:
                    triage_stats = run_triage_for_upload(
                        conn,
                        eff_df,
                        message_ids,
                        skip_llm=_env_bool("SKIP_LLM_TRIAGE", False),
                    )
                    for k, v in triage_stats.items():
                        if isinstance(v, (int, float)):
                            m[k] = float(v)
                    stages["triage"] = triage_stats
                    record_ingest_stage(ingest_run_id, "triage", metrics=dict(m))
                except Exception as exc:
                    record_ingest_stage(
                        ingest_run_id,
                        "triage",
                        status="failed",
                        metrics={"error": str(exc)},
                    )
                    raise
        else:
            stages["triage"] = {"skipped": True}

        if _env_bool("RUN_ENTITY_EXTRACTION", False):
            with tracker.stage(
                "entity_extraction",
                run_type="ingestion",
                params={"ingest_run_id": ingest_run_id},
            ) as m:
                try:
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
                    record_ingest_stage(ingest_run_id, "entity_extraction", metrics=dict(m))
                except Exception as exc:
                    record_ingest_stage(
                        ingest_run_id,
                        "entity_extraction",
                        status="failed",
                        metrics={"error": str(exc)},
                    )
                    raise
        else:
            stages["entity_extraction"] = {
                "skipped": True,
                "reason": "RUN_ENTITY_EXTRACTION not enabled",
            }

        with tracker.stage("chunking", run_type="ingestion", params={"ingest_run_id": ingest_run_id}) as m:
            try:
                if not _env_bool("RUN_EMBED_ON_INGEST", False):
                    m["skipped"] = 1.0
                else:
                    m["skipped"] = 0.0
                record_ingest_stage(ingest_run_id, "chunking", metrics=dict(m))
            except Exception as exc:
                record_ingest_stage(
                    ingest_run_id,
                    "chunking",
                    status="failed",
                    metrics={"error": str(exc)},
                )
                raise

        with tracker.stage(
            "embedding_generation",
            run_type="ingestion",
            params={"ingest_run_id": ingest_run_id},
        ) as m:
            try:
                if not _env_bool("RUN_EMBED_ON_INGEST", False):
                    m["skipped"] = 1.0
                else:
                    m["skipped"] = 0.0
                record_ingest_stage(ingest_run_id, "embedding_generation", metrics=dict(m))
            except Exception as exc:
                record_ingest_stage(
                    ingest_run_id,
                    "embedding_generation",
                    status="failed",
                    metrics={"error": str(exc)},
                )
                raise

        with tracker.stage("neo4j_loader", run_type="ingestion", params={"ingest_run_id": ingest_run_id}) as m:
            try:
                m["skipped"] = 1.0
                get_tracker()._set_tags({"neo4j": "not_configured"})
                record_ingest_stage(ingest_run_id, "neo4j_loader", metrics=dict(m))
            except Exception as exc:
                record_ingest_stage(
                    ingest_run_id,
                    "neo4j_loader",
                    status="failed",
                    metrics={"error": str(exc)},
                )
                raise

        with tracker.stage("final_commit", run_type="ingestion", params={"ingest_run_id": ingest_run_id}) as m:
            try:
                db_counts = table_counts(conn)
                m["tables"] = float(len(db_counts))
                if errors:
                    success = False
                else:
                    success = True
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
                if success:
                    status = "success"
                else:
                    status = "failed"
                record_ingest_stage(
                    ingest_run_id,
                    "ingest_complete",
                    status=status,
                    metrics={"message_ids": message_ids, "rows": len(unified)},
                )
                merge_stage_metrics(
                    numeric_metrics(
                        {
                            "records_processed": len(unified),
                            "messages_processed": len(message_ids),
                        }
                    )
                )
                record_ingest_stage(ingest_run_id, "final_commit", metrics=dict(m))
                return result
            except Exception as exc:
                record_ingest_stage(
                    ingest_run_id,
                    "final_commit",
                    status="failed",
                    metrics={"error": str(exc)},
                )
                raise
    finally:
        conn.close()
