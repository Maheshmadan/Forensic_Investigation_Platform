"""Ingest API service — full pipeline via ingest.orchestrator."""

import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ingest.orchestrator import run_full_ingest  # noqa: E402
from ingest.runs import (  # noqa: E402
    attach_message_ids,
    register_ingest_run,
    record_ingest_stage,
)
from observability.tracker import get_tracker  # noqa: E402
from observability.context import merge_stage_metrics, numeric_metrics  # noqa: E402

log = logging.getLogger(__name__)


def api_safe_value(value):
    if isinstance(value, pd.DataFrame):
        col_list = []
        for col in value.columns:
            col_list.append(col)
        return {"row_count": int(len(value)), "columns": col_list}
    if isinstance(value, pd.Series):
        return value.to_dict()
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            out[str(k)] = api_safe_value(v)
        return out
    if isinstance(value, (list, tuple)):
        out_list = []
        for v in value:
            out_list.append(api_safe_value(v))
        return out_list
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def api_safe_stats(stats):
    return api_safe_value(stats)


def build_ingest_api_data(stats):
    """Shape ingest response: always surface ingest_run_id and upload triage hint."""
    data = api_safe_stats(stats)
    run_id = data.get("ingest_run_id") or stats.get("ingest_run_id")
    message_ids = data.get("message_ids")
    if isinstance(message_ids, list):
        data["upload_message_count"] = len(message_ids)
    if run_id:
        data["ingest_run_id"] = run_id
        data["triage_stats_upload"] = {
            "endpoint": "POST /triage/stats/upload",
            "body": {"run_id": run_id},
        }
    return data


def ingest_email(
    input_folder=None,
    zip_path=None,
    limit=None,
    run_id=None,
    run_downstream=True,
):
    from data_extraction.pipeline import PipelineConfig, run_pipeline

    input_label = input_folder or zip_path or "email"
    ingest_run_id = register_ingest_run(run_id, source="email", input_label=input_label)
    started_at = datetime.now(timezone.utc).isoformat()
    tracker = get_tracker()

    with tracker.stage(
        "file_upload",
        run_type="ingestion",
        params={"input": input_label, "ingest_run_id": ingest_run_id},
    ):
        pass

    cfg = PipelineConfig(input_folder=input_folder, zip_file=zip_path, run_dedup=True)
    with tracker.stage("parsing", run_type="ingestion", params={"ingest_run_id": ingest_run_id}) as parse_m:
        result = run_pipeline(cfg)
        if result.extraction_stats:
            for k, v in result.extraction_stats.items():
                if isinstance(v, (int, float)):
                    parse_m[k] = float(v)

    if not result.success:
        record_ingest_stage(
            ingest_run_id,
            "ingest_failed",
            status="failed",
            metrics={"errors": result.errors},
        )
        return build_ingest_api_data({
            "source": "email",
            "success": False,
            "ingest_run_id": ingest_run_id,
            "errors": result.errors,
            "extraction_stats": result.extraction_stats,
        })

    with tracker.stage("cleaning", run_type="ingestion") as clean_m:
        if result.normalized_df is not None:
            email_df = result.normalized_df
        else:
            email_df = pd.DataFrame()
        if limit and not email_df.empty:
            email_df = email_df.head(limit)
        clean_m["rows_normalized"] = float(len(email_df))

    if not run_downstream:
        from utils.database import get_connection, init_schema
        from database_setup import ensure_message_table
        from ingest.orchestrator import _message_ids_from_df, _upsert_message_table
        from data_extraction.combine import combine_unified_messages
        from ingest.id_allocator import IdAllocator

        conn = get_connection()
        try:
            init_schema(conn)
            ensure_message_table(conn)
            alloc = IdAllocator.from_connection(conn)
            unified = combine_unified_messages(email_df, None, alloc)
            n = _upsert_message_table(conn, unified)
            message_ids = _message_ids_from_df(unified)
            attach_message_ids(ingest_run_id, message_ids)
            record_ingest_stage(
                ingest_run_id,
                "ingest_complete",
                metrics={"message_ids": message_ids, "rows_upserted": n, "mode": "message_table_only"},
            )
            stats = {
                "source": "email",
                "success": True,
                "ingest_run_id": ingest_run_id,
                "message_ids": message_ids,
                "rows_upserted": n,
                "mode": "message_table_only",
            }
        finally:
            conn.close()
    else:
        stats = run_full_ingest(
            email_df=email_df,
            chat_df=None,
            run_id=ingest_run_id,
            input_label=input_folder or zip_path or "email",
        )
        stats["source"] = "email"
        stats["input_path"] = input_folder or zip_path
        stats["extraction_stats"] = result.extraction_stats
        stats["duration_seconds"] = result.duration_seconds

    if "started_at" not in stats:
        stats["started_at"] = started_at
    stats["ingest_run_id"] = ingest_run_id
    attach_message_ids(ingest_run_id, stats.get("message_ids") or [])
    merge_stage_metrics(numeric_metrics(stats))
    return build_ingest_api_data(stats)


def ingest_chat(csv_path=None, run_id=None, run_downstream=True):
    from data_extraction.chats import chat_normalization

    if csv_path:
        path = Path(csv_path)
    else:
        path = ROOT / "phase 1" / "chats" / "chats.csv"
    if not path.exists():
        raise FileNotFoundError("Chat CSV not found: " + str(path))

    ingest_run_id = register_ingest_run(run_id, source="chat", input_label=str(path))
    tracker = get_tracker()

    with tracker.stage(
        "file_upload",
        run_type="ingestion",
        params={"csv_path": str(path), "ingest_run_id": ingest_run_id},
    ) as m:
        raw = pd.read_csv(path, encoding="utf-8", on_bad_lines="skip")
        m["rows_read"] = float(len(raw))

    with tracker.stage("cleaning", run_type="ingestion") as m:
        chat_df = chat_normalization(raw)
        m["rows_normalized"] = float(len(chat_df))

    stats = run_full_ingest(
        email_df=None,
        chat_df=chat_df,
        run_id=ingest_run_id,
        input_label=str(path),
    )
    stats["source"] = "chat"
    stats["input_path"] = str(path)
    stats["rows_read"] = int(len(raw))
    stats["rows_normalized"] = int(len(chat_df))
    stats["ingest_run_id"] = ingest_run_id
    attach_message_ids(ingest_run_id, stats.get("message_ids") or [])
    record_ingest_stage(
        ingest_run_id,
        "ingest_complete",
        params={"csv_path": str(path), "source": "chat"},
        metrics={"message_ids": stats.get("message_ids", []), "rows_normalized": len(chat_df)},
    )
    merge_stage_metrics(numeric_metrics(stats))
    return build_ingest_api_data(stats)
