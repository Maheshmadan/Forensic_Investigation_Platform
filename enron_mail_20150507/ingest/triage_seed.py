"""Seed triage rows from ingest effective_body dataframe."""

from __future__ import annotations

import logging
from typing import Any

import psycopg2.extras

from ingest.db_load import parse_int_id

log = logging.getLogger(__name__)


def _has_text(val: Any) -> bool:
    if val is None:
        return False
    s = str(val).strip()
    return bool(s) and s.lower() not in ("na", "nan", "none", "")


def seed_triage_from_dataframe(conn, eff_df, *, message_ids: list[str] | None = None) -> int:
    from triage.effective_body import compute_effective_body_row
    from triage.triage_db import ensure_triage_table

    ensure_triage_table(conn)
    allow = set(message_ids) if message_ids else None
    prev_clean_by_thread: dict[str, str | None] = {}
    inserts: list[tuple] = []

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

        inserts.append(
            (
                csv_mid,
                csv_tid,
                str(row.get("source_message_id") or "") or None,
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
