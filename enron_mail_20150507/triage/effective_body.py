
from __future__ import annotations

import csv
import logging
import sys
from pathlib import Path
from typing import Any, Iterator
import psycopg2.extras

from triage_db import db_cursor, effective_body_csv_path, ensure_triage_table, get_connection, load_config
from ids import normalize_csv_id, parse_int_id
log = logging.getLogger(__name__)

csv.field_size_limit(min(sys.maxsize, 2**27))
CSV_ENCODING = "utf-8"


def _has_text(val: Any) -> bool:
    if val is None:
        return False
    s = str(val).strip()
    return bool(s) and s.lower() not in ("na", "nan", "none", "")


def compute_effective_body_row(
    clean_body: Any,
    raw_body_combined: Any,
    prev_clean_body: str | None,
) -> tuple[str, str | None]:
    if _has_text(clean_body):
        return str(clean_body).strip(), "clean_body"
    if _has_text(raw_body_combined):
        return str(raw_body_combined).strip(), "raw_body"
    if _has_text(prev_clean_body):
        return str(prev_clean_body).strip(), "thread_fallback"
    return "", None


def iter_csv_messages(
    path: Path,
    *,
    filter_csv_message_ids: set[str] | None = None,
    limit: int | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield one dict per CSV row with normalized source IDs."""
    count = 0
    with path.open(newline="", encoding=CSV_ENCODING, errors="replace") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            return
        for row in reader:
            csv_mid = normalize_csv_id(row.get("message_id"))
            csv_tid = normalize_csv_id(row.get("thread_id"))
            if not csv_mid or not csv_tid:
                continue
            if filter_csv_message_ids is not None and csv_mid not in filter_csv_message_ids:
                continue
            mid_int = parse_int_id(csv_mid)
            tid_int = parse_int_id(csv_tid)
            if mid_int is None or tid_int is None:
                continue
            yield {
                "message_id": csv_mid,
                "thread_id": csv_tid,
                "source_message_id": normalize_csv_id(row.get("source_message_id")) or "",
                "message_id_int": mid_int,
                "thread_id_int": tid_int,
                "clean_body": row.get("clean_body"),
                "raw_body_combined": row.get("raw_body_combined"),
            }
            count += 1
            if limit is not None and count >= limit:
                return


def load_messages_db_lookup(conn, message_id_ints: set[int] | None = None) -> dict[int, dict]:
    sql = """
        SELECT message_id, thread_id, date_utc, sender_id, clean_body,
               effective_body, body_source, source_message_id, subject
        FROM messages
    """
    params: tuple = ()
    if message_id_ints:
        sql += " WHERE message_id = ANY(%s)"
        params = (list(message_id_ints),)
    out: dict[int, dict] = {}
    with db_cursor(conn) as cur:
        cur.execute(sql, params)
        for r in cur.fetchall():
            out[int(r["message_id"])] = dict(r)
    return out


def participant_fields_lookup_from_dataframe(
    df,
    *,
    filter_message_ids: set[str] | None = None,
) -> dict[str, dict[str, str]]:
    """Build key-person lookup from in-memory message/effective_body rows (ingest API path)."""
    lookup: dict[str, dict[str, str]] = {}
    if df is None or getattr(df, "empty", True):
        return lookup
    for _, raw in df.iterrows():
        csv_mid = normalize_csv_id(raw.get("message_id"))
        if not csv_mid:
            continue
        if filter_message_ids and csv_mid not in filter_message_ids:
            continue
        lookup[csv_mid] = {
            "from_email": str(raw.get("from_email") or "").strip().lower(),
            "to_email": str(raw.get("to_email") or "").strip().lower(),
            "sender_name": str(raw.get("sender_name") or "").strip(),
            "receiver_names": str(raw.get("receiver_names") or "").strip(),
            "subject": str(raw.get("subject") or "").strip(),
        }
    return lookup


def load_participant_fields_lookup(
    cfg: dict | None = None,
    filter_csv_message_ids: set[str] | None = None,
    *,
    message_df=None,
) -> dict[str, dict[str, str]]:
    """message_id (TEXT) -> sender/receiver fields for key-person checks."""
    if message_df is not None:
        return participant_fields_lookup_from_dataframe(
            message_df, filter_message_ids=filter_csv_message_ids
        )

    path = effective_body_csv_path(cfg)
    if not path.is_file():
        log.warning("effective_body.csv missing at %s; returning empty participant lookup", path)
        return {}

    lookup: dict[str, dict[str, str]] = {}
    with path.open(newline="", encoding=CSV_ENCODING, errors="replace") as fh:
        reader = csv.DictReader(fh)
        for raw in reader:
            csv_mid = normalize_csv_id(raw.get("message_id"))
            if not csv_mid:
                continue
            if filter_csv_message_ids and csv_mid not in filter_csv_message_ids:
                continue
            lookup[csv_mid] = {
                "from_email": str(raw.get("from_email") or "").strip().lower(),
                "to_email": str(raw.get("to_email") or "").strip().lower(),
                "sender_name": str(raw.get("sender_name") or "").strip(),
                "receiver_names": str(raw.get("receiver_names") or "").strip(),
                "subject": str(raw.get("subject") or "").strip(),
            }
    return lookup


def seed_triage_rows(
    conn,
    cfg: dict | None = None,
    *,
    filter_csv_message_ids: set[str] | None = None,
    csv_limit: int | None = None,
    only_message_id_ints: set[int] | None = None,
) -> int:
    """
    Insert triage rows using CSV message_id / thread_id (TEXT), not auto-increment integers.
    """
    ensure_triage_table(conn)
    path = effective_body_csv_path(cfg)
    db_msgs = load_messages_db_lookup(conn, only_message_id_ints)

    prev_clean_by_thread: dict[str, str | None] = {}
    inserts: list[tuple] = []

    for row in iter_csv_messages(
        path,
        filter_csv_message_ids=filter_csv_message_ids,
        limit=csv_limit,
    ):
        mid_int = row["message_id_int"]
        if only_message_id_ints is not None and mid_int not in only_message_id_ints:
            continue
        if only_message_id_ints is not None and mid_int not in db_msgs:
            continue

        csv_tid = row["thread_id"]
        csv_mid = row["message_id"]
        db_row = db_msgs.get(mid_int, {})
        db_eff = db_row.get("effective_body") if db_row else None
        db_src = db_row.get("body_source") if db_row else None

        if _has_text(db_eff):
            body = str(db_eff).strip()
            source = str(db_src or "messages_db").strip()
        else:
            clean = row.get("clean_body")
            if not _has_text(clean) and db_row:
                clean = db_row.get("clean_body")
            prev = prev_clean_by_thread.get(csv_tid)
            raw = row.get("raw_body_combined")
            body, source = compute_effective_body_row(clean, raw, prev)
            if _has_text(clean):
                prev_clean_by_thread[csv_tid] = str(clean).strip()
            source = source or "csv_fallback"

        src_msg = row.get("source_message_id") or (
            db_row.get("source_message_id") if db_row else None
        )

        inserts.append(
            (
                csv_mid,
                csv_tid,
                src_msg or None,
                mid_int,
                row["thread_id_int"],
                body or None,
                source,
            )
        )

    if not inserts:
        log.warning("No triage rows to insert — check CSV path and messages table")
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


def validate_triage_ids(conn, cfg: dict | None = None) -> bool:
    from triage_db import _triage_pk_is_text, print_triage_schema

    cfg = cfg or load_config()
    print("--- Check 1: triage schema ---")
    print_triage_schema(conn)
    if not _triage_pk_is_text(conn):
        log.error("FAIL: message_id is not TEXT")
        return False

    with db_cursor(conn) as cur:
        cur.execute(
            "SELECT message_id, thread_id, source_message_id FROM triage LIMIT 5"
        )
        sample = [dict(r) for r in cur.fetchall()]
    print("--- Check 2: first 5 IDs ---")
    for r in sample:
        print(f"  {r}")
    if sample and str(sample[0]["message_id"]).isdigit() and len(str(sample[0]["message_id"])) < 4:
        log.error("FAIL: message_id looks like sequential integer, not CSV (MSG0003)")
        return False

    path = effective_body_csv_path(cfg)
    with db_cursor(conn) as cur:
        cur.execute("SELECT message_id FROM triage LIMIT 1")
        row = cur.fetchone()
    if row:
        test_id = row["message_id"]
        found = False
        for r in iter_csv_messages(path, limit=50000):
            if r["message_id"] == test_id:
                found = True
                break
        print(f"--- Check 3: triage id {test_id!r} in CSV: {found} ---")
        if not found:
            log.error("FAIL: triage message_id not found in source CSV")
            return False

    log.info("PASS: triage IDs match CSV source")
    return True
