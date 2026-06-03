
from __future__ import annotations

import re
from typing import Any

import pandas as pd
import psycopg2.extras

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from observability.decorators import track_database  # noqa: E402


def parse_int_id(val):
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    s = str(val).strip()
    m = re.search(r"(\d+)$", s)
    return int(m.group(1)) if m else None


def _has_text(val) -> bool:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return False
    s = str(val).strip()
    return bool(s) and s.lower() not in ("nan", "none", "na")


def build_sender_map_from_mp(mp_df: pd.DataFrame) -> dict[int, int]:
    mp = mp_df[mp_df["role"].astype(str).str.lower() == "from"].copy()
    mp["message_id"] = mp["message_id"].map(parse_int_id)
    mp["participant_id"] = mp["participant_id"].map(parse_int_id)
    mp = mp.dropna(subset=["message_id", "participant_id"])
    return dict(zip(mp["message_id"].astype(int), mp["participant_id"].astype(int)))


@track_database("insert_participants")
def load_participants_df(conn, participants_df: pd.DataFrame) -> int:
    rows = []
    for _, r in participants_df.iterrows():
        pid = parse_int_id(r.get("participant_id"))
        if pid is None:
            continue
        rows.append(
            (
                pid,
                r.get("display_name"),
                r.get("raw_name"),
                r.get("email_address"),
                r.get("normalized_email"),
                r.get("organization"),
                pd.to_datetime(r.get("first_seen_date"), errors="coerce"),
                pd.to_datetime(r.get("last_seen_date"), errors="coerce"),
                int(r["message_count"]) if _has_text(r.get("message_count")) else None,
                str(r.get("ingested_at") or ""),
            )
        )
    if not rows:
        return 0
    with conn.cursor() as cur:
        psycopg2.extras.execute_batch(
            cur,
            """
            INSERT INTO participants (
                participant_id, display_name, raw_name, email_address,
                normalized_email, organization, first_seen_date, last_seen_date,
                message_count, ingested_at
            ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
            ON CONFLICT (participant_id) DO NOTHING
            """,
            rows,
            page_size=500,
        )
    conn.commit()
    return len(rows)


@track_database("insert_threads")
def load_threads_df(conn, threads_df: pd.DataFrame) -> int:
    rows = []
    for _, r in threads_df.iterrows():
        tid = parse_int_id(r.get("thread_id"))
        if tid is None:
            continue
        subj = r.get("subject")
        if not _has_text(subj):
            subj = None
        rows.append(
            (
                tid,
                r.get("source_thread_id") if _has_text(r.get("source_thread_id")) else None,
                subj,
                pd.to_datetime(r.get("start_date_utc"), errors="coerce", utc=True),
                pd.to_datetime(r.get("end_date_utc"), errors="coerce", utc=True),
                int(r["message_count"]) if _has_text(r.get("message_count")) else 0,
                int(r["participant_count"]) if _has_text(r.get("participant_count")) else 0,
                int(r["max_forward_depth"]) if _has_text(r.get("max_forward_depth")) else 1,
                r.get("source"),
            )
        )
    if not rows:
        return 0
    with conn.cursor() as cur:
        psycopg2.extras.execute_batch(
            cur,
            """
            INSERT INTO threads (
                thread_id, source_thread_id, subject, start_date_utc, end_date_utc,
                message_count, participant_count, max_forward_depth, source
            ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
            ON CONFLICT (thread_id) DO NOTHING
            """,
            rows,
            page_size=500,
        )
    conn.commit()
    return len(rows)


@track_database("insert_message_participants")
def load_message_participants_df(conn, mp_df: pd.DataFrame) -> int:
    rows = []
    for _, r in mp_df.iterrows():
        mid = parse_int_id(r.get("message_id"))
        pid = parse_int_id(r.get("participant_id"))
        role = str(r.get("role") or "").strip().lower()
        if mid is None or pid is None or not role:
            continue
        rows.append((mid, pid, role))
    if not rows:
        return 0
    with conn.cursor() as cur:
        psycopg2.extras.execute_batch(
            cur,
            """
            INSERT INTO message_participants (message_id, participant_id, role)
            VALUES (%s,%s,%s)
            ON CONFLICT DO NOTHING
            """,
            rows,
            page_size=1000,
        )
    conn.commit()
    return len(rows)


@track_database("insert_messages")
def load_messages_df(conn, eff_df: pd.DataFrame, sender_map: dict[int, int]) -> int:
    rows = []
    skipped = 0
    for _, r in eff_df.iterrows():
        mid = parse_int_id(r.get("message_id"))
        tid = parse_int_id(r.get("thread_id"))
        if mid is None or tid is None or not _has_text(r.get("effective_body")):
            skipped += 1
            continue
        clean = r.get("clean_body")
        clean_s = str(clean).strip() if _has_text(clean) else None
        subj = r.get("subject") if _has_text(r.get("subject")) else None
        rows.append(
            (
                mid,
                str(r.get("source_message_id") or ""),
                tid,
                parse_int_id(r.get("parent_message_id")),
                int(r["forward_depth"]) if _has_text(r.get("forward_depth")) else None,
                pd.to_datetime(r.get("date_utc"), errors="coerce", utc=True),
                sender_map.get(mid),
                clean_s,
                str(r["effective_body"]).strip(),
                str(r.get("body_source") or ""),
                subj,
                r.get("source"),
            )
        )
    if not rows:
        return 0
    with conn.cursor() as cur:
        psycopg2.extras.execute_batch(
            cur,
            """
            INSERT INTO messages (
                message_id, source_message_id, thread_id, parent_message_id,
                forward_depth, date_utc, sender_id, clean_body, effective_body,
                body_source, subject, source
            ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
            ON CONFLICT (message_id) DO NOTHING
            """,
            rows,
            page_size=500,
        )
    conn.commit()
    return len(rows)


def load_core_relational_tables(
    conn,
    *,
    participants_df: pd.DataFrame,
    threads_df: pd.DataFrame,
    mp_df: pd.DataFrame,
    eff_df: pd.DataFrame,
) -> dict[str, int]:
    sender_map = build_sender_map_from_mp(mp_df)
    return {
        "participants": load_participants_df(conn, participants_df),
        "threads": load_threads_df(conn, threads_df),
        "message_participants": load_message_participants_df(conn, mp_df),
        "messages": load_messages_df(conn, eff_df, sender_map),
    }
