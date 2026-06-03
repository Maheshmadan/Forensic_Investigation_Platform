"""Run triage substeps for a single ingest batch (message_id list)."""

from __future__ import annotations

import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_TRIAGE_DIR = _ROOT / "triage"
if str(_TRIAGE_DIR) not in sys.path:
    sys.path.insert(0, str(_TRIAGE_DIR))
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ingest.db_load import parse_int_id  # noqa: E402
from ingest.triage_seed import seed_triage_from_dataframe  # noqa: E402
from observability.mlflow_manager import get_manager  # noqa: E402

log = logging.getLogger(__name__)


def run_triage_for_upload(
    conn,
    eff_df,
    message_ids: list[str],
    *,
    skip_llm: bool = False,
) -> dict[str, int]:
    from triage.ops import stamp_processed_at
    from triage.duplication import run_duplication
    from triage.effective_body import load_participant_fields_lookup
    from triage.prioritisation import run_prioritisation
    from triage.relevancy import run_relevancy
    from triage.triage_db import db_cursor, ensure_triage_table, load_config

    cfg = load_config()
    ensure_triage_table(conn, migrate_schema=True)
    mgr = get_manager()
    stats: dict[str, int] = {}

    with mgr.stage("email_loading", run_type="triage") as m:
        stats["seeded"] = seed_triage_from_dataframe(conn, eff_df, message_ids=message_ids)
        m["seeded"] = float(stats["seeded"])

    only_ints = {i for m in message_ids if (i := parse_int_id(m)) is not None}

    with db_cursor(conn) as cur:
        cur.execute(
            """
            SELECT message_id FROM triage
            WHERE message_id = ANY(%s)
            """,
            (message_ids,),
        )
        csv_message_ids = [r["message_id"] for r in cur.fetchall()]

    participant_lookup = load_participant_fields_lookup(
        cfg,
        filter_csv_message_ids=set(csv_message_ids),
        message_df=eff_df,
    )

    with mgr.stage("priority_detection", run_type="triage") as m:
        stats["prioritised"] = run_prioritisation(
            conn, cfg, message_ids=csv_message_ids, participant_lookup=participant_lookup
        )
        m["priority_time"] = m.get("duration_sec", 0)
        m["prioritised"] = float(stats["prioritised"])

    with mgr.stage("classification", run_type="triage") as m:
        stats["labeled"] = run_relevancy(
            conn,
            cfg,
            message_ids=csv_message_ids,
            use_llm=not skip_llm,
            llm_all=False,
        )
        m["classification_time"] = m.get("duration_sec", 0)
        m["labeled"] = float(stats["labeled"])

    with mgr.stage("duplication", run_type="triage") as m:
        thread_filter = None
        if only_ints:
            with db_cursor(conn) as cur:
                cur.execute(
                    """
                    SELECT DISTINCT thread_id_int FROM triage
                    WHERE message_id = ANY(%s)
                    """,
                    (message_ids,),
                )
                thread_filter = {int(r["thread_id_int"]) for r in cur.fetchall()}
        stats["cluster_updated"] = run_duplication(conn, cfg, thread_ids_filter=thread_filter)
        m["cluster_updated"] = float(stats["cluster_updated"])

    with mgr.stage("recommendation", run_type="triage") as m:
        stamp_processed_at(conn, csv_message_ids)
        m["completed"] = 1.0

    return stats
