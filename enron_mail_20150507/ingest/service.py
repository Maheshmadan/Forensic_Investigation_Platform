"""Ingest API service — full pipeline via ingest.orchestrator."""

from __future__ import annotations

import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ingest.orchestrator import run_full_ingest  # noqa: E402
from ingest.runs import new_run_id, record_ingest_stage  # noqa: E402
from ingest.serialize import api_safe_stats  # noqa: E402
from observability.metrics import numeric_metrics  # noqa: E402
from observability.mlflow_manager import get_manager  # noqa: E402
from observability.tracing import merge_stage_metrics  # noqa: E402

log = logging.getLogger(__name__)


def ingest_email(
    input_folder: Optional[str] = None,
    zip_path: Optional[str] = None,
    limit: Optional[int] = None,
    *,
    run_id: Optional[str] = None,
    run_downstream: bool = True,
) -> dict[str, Any]:
    from data_extraction.pipeline import PipelineConfig, run_pipeline

    ingest_run_id = run_id or new_run_id()
    started_at = datetime.now(timezone.utc).isoformat()
    mgr = get_manager()

    with mgr.stage(
        "file_upload",
        run_type="ingestion",
        params={"input": input_folder or zip_path, "ingest_run_id": ingest_run_id},
    ):
        pass

    cfg = PipelineConfig(input_folder=input_folder, zip_file=zip_path, run_dedup=True)
    with mgr.stage("parsing", run_type="ingestion", params={"ingest_run_id": ingest_run_id}) as parse_m:
        result = run_pipeline(cfg)
        if result.extraction_stats:
            parse_m.update(
                {k: float(v) for k, v in result.extraction_stats.items() if isinstance(v, (int, float))}
            )

    if not result.success:
        return {
            "source": "email",
            "success": False,
            "ingest_run_id": ingest_run_id,
            "errors": result.errors,
            "extraction_stats": result.extraction_stats,
        }

    with mgr.stage("cleaning", run_type="ingestion") as clean_m:
        email_df = result.normalized_df if result.normalized_df is not None else pd.DataFrame()
        if limit and not email_df.empty:
            email_df = email_df.head(limit)
        clean_m["rows_normalized"] = float(len(email_df))

    if not run_downstream:
        from database import get_connection, init_schema
        from ingest.orchestrator import _message_ids_from_df, _upsert_message_table
        from data_extraction.combine import combine_unified_messages
        from ingest.id_allocator import IdAllocator
        from schema.message_table import ensure_message_table

        conn = get_connection()
        try:
            init_schema(conn)
            ensure_message_table(conn)
            alloc = IdAllocator.from_connection(conn)
            unified = combine_unified_messages(email_df, None, alloc)
            n = _upsert_message_table(conn, unified)
            stats = {
                "source": "email",
                "success": True,
                "ingest_run_id": ingest_run_id,
                "message_ids": _message_ids_from_df(unified),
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

    stats.setdefault("started_at", started_at)
    merge_stage_metrics(numeric_metrics(stats))
    return api_safe_stats(stats)


def ingest_chat(
    csv_path: Optional[str] = None,
    *,
    run_id: Optional[str] = None,
    run_downstream: bool = True,
) -> dict[str, Any]:
    from data_extraction.chats import chat_normalization

    path = Path(csv_path) if csv_path else (ROOT / "phase 1" / "chats" / "chats.csv")
    if not path.exists():
        raise FileNotFoundError(f"Chat CSV not found: {path}")

    ingest_run_id = run_id or new_run_id()
    mgr = get_manager()

    with mgr.stage("file_upload", run_type="ingestion", params={"csv_path": str(path)}) as m:
        raw = pd.read_csv(path, encoding="utf-8", on_bad_lines="skip")
        m["rows_read"] = float(len(raw))

    with mgr.stage("cleaning", run_type="ingestion") as m:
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
    record_ingest_stage(
        ingest_run_id,
        "ingest_chat",
        params={"csv_path": str(path)},
        metrics={"message_ids": stats.get("message_ids", []), "rows_normalized": len(chat_df)},
    )
    merge_stage_metrics(numeric_metrics(stats))
    return api_safe_stats(stats)
