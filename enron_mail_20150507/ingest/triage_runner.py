"""Run triage substeps for a single ingest batch (message_id list)."""

import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import psycopg2.extras

_ROOT = Path(__file__).resolve().parents[1]
_TRIAGE_DIR = _ROOT / "triage"
if str(_TRIAGE_DIR) not in sys.path:
    sys.path.insert(0, str(_TRIAGE_DIR))
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ingest.db_load import parse_int_id  # noqa: E402
from observability.tracker import get_tracker  # noqa: E402

log = logging.getLogger(__name__)


def _has_text(val):
    if val is None:
        return False
    s = str(val).strip()
    if not s:
        return False
    if s.lower() in ("na", "nan", "none", ""):
        return False
    return True


def seed_triage_from_dataframe(conn, eff_df, message_ids=None):
    from triage.effective_body import compute_effective_body_row
    from triage.triage_db import ensure_triage_table

    ensure_triage_table(conn)
    if message_ids:
        allow = set(message_ids)
    else:
        allow = None
    prev_clean_by_thread = {}
    inserts = []

    for _, row in eff_df.iterrows():
        csv_mid = str(row.get("message_id") or "").strip()
        csv_tid = str(row.get("thread_id") or "").strip()
        if not csv_mid or not csv_tid:
            continue
        if allow is not None and csv_mid not in allow:
            continue
        mid_int = parse_int_id(csv_mid)
        tid_int = parse_int_id(csv_tid)
        if mid_int is None or tid_int is None:
            continue

        body = None
        source = None
        if _has_text(row.get("effective_body")):
            body = str(row["effective_body"]).strip()
            source = str(row.get("body_source") or "ingest_effective_body").strip()
        else:
            clean = row.get("clean_body")
            prev = prev_clean_by_thread.get(csv_tid)
            raw = row.get("raw_body_combined")
            body, source = compute_effective_body_row(clean, raw, prev)
            if _has_text(clean):
                prev_clean_by_thread[csv_tid] = str(clean).strip()

        source_msg_id = str(row.get("source_message_id") or "") or None
        inserts.append(
            (
                csv_mid,
                csv_tid,
                source_msg_id,
                mid_int,
                tid_int,
                body or None,
                source,
            )
        )

    if not inserts:
        log.warning("No triage rows to seed from dataframe")
        return 0

    with conn.cursor() as cur:
        psycopg2.extras.execute_batch(
            cur,
            """
            INSERT INTO triage (
                message_id, thread_id, source_message_id,
                message_id_int, thread_id_int,
                effective_body, effective_body_source
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (message_id) DO NOTHING
            """,
            inserts,
            page_size=500,
        )
    conn.commit()
    return len(inserts)


def stamp_processed_at(conn, message_ids=None):
    now = datetime.now(timezone.utc)
    with conn.cursor() as cur:
        if message_ids:
            update_rows = []
            for mid in message_ids:
                update_rows.append((now, mid))
            cur.executemany(
                "UPDATE triage SET processed_at = %s WHERE message_id = %s AND processed_at IS NULL",
                update_rows,
            )
        else:
            cur.execute(
                "UPDATE triage SET processed_at = %s WHERE processed_at IS NULL",
                (now,),
            )
    conn.commit()


def run_triage_for_upload(conn, eff_df, message_ids, skip_llm=False):
    from triage.duplication import run_duplication
    from triage.effective_body import load_participant_fields_lookup
    from triage.prioritisation import run_prioritisation
    from triage.relevancy import run_relevancy
    from triage.triage_db import db_cursor, ensure_triage_table, load_config

    cfg = load_config()
    ensure_triage_table(conn, migrate_schema=True)
    tracker = get_tracker()
    stats = {}

    with tracker.stage("email_loading", run_type="triage") as m:
        stats["seeded"] = seed_triage_from_dataframe(conn, eff_df, message_ids=message_ids)
        m["seeded"] = float(stats["seeded"])

    only_ints = set()
    for mid in message_ids:
        parsed = parse_int_id(mid)
        if parsed is not None:
            only_ints.add(parsed)

    with db_cursor(conn) as cur:
        cur.execute(
            """
            SELECT message_id FROM triage
            WHERE message_id = ANY(%s)
            """,
            (message_ids,),
        )
        csv_message_ids = []
        for r in cur.fetchall():
            csv_message_ids.append(r["message_id"])

    participant_lookup = load_participant_fields_lookup(
        cfg,
        filter_csv_message_ids=set(csv_message_ids),
        message_df=eff_df,
    )

    with tracker.stage("priority_detection", run_type="triage") as m:
        stats["prioritised"] = run_prioritisation(
            conn, cfg, message_ids=csv_message_ids, participant_lookup=participant_lookup
        )
        m["prioritised"] = float(stats["prioritised"])

    with tracker.stage("classification", run_type="triage") as m:
        stats["labeled"] = run_relevancy(
            conn,
            cfg,
            message_ids=csv_message_ids,
            use_llm=not skip_llm,
            llm_all=False,
        )
        m["labeled"] = float(stats["labeled"])

    with tracker.stage("duplication", run_type="triage") as m:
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
                thread_filter = set()
                for r in cur.fetchall():
                    thread_filter.add(int(r["thread_id_int"]))
        stats["cluster_updated"] = run_duplication(conn, cfg, thread_ids_filter=thread_filter)
        m["cluster_updated"] = float(stats["cluster_updated"])

    with tracker.stage("recommendation", run_type="triage") as m:
        stamp_processed_at(conn, csv_message_ids)
        m["completed"] = 1.0

    return stats
