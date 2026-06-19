
import re
import sys
from pathlib import Path

import pandas as pd
import psycopg2.extras

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from observability.tracker import get_tracker  # noqa: E402


def parse_int_id(val):
    if val is None:
        return None
    if isinstance(val, float) and pd.isna(val):
        return None
    s = str(val).strip()
    m = re.search(r"(\d+)$", s)
    if m:
        return int(m.group(1))
    return None


def has_text_value(val):
    if val is None:
        return False
    if isinstance(val, float) and pd.isna(val):
        return False
    s = str(val).strip()
    if not s:
        return False
    lower = s.lower()
    if lower in ("nan", "none", "na"):
        return False
    return True


def build_sender_map_from_mp(mp_df):
    mp = mp_df.copy()
    mp = mp[mp["role"].astype(str).str.lower() == "from"]

    mp["message_id"] = mp["message_id"].map(parse_int_id)
    mp["participant_id"] = mp["participant_id"].map(parse_int_id)
    mp = mp.dropna(subset=["message_id", "participant_id"])

    result = {}
    for idx, row in mp.iterrows():
        mid = int(row["message_id"])
        pid = int(row["participant_id"])
        result[mid] = pid
    return result


def load_participants_df(conn, participants_df):
    tracker = get_tracker()
    with tracker.database_op("insert_participants", backend="postgresql") as metrics:
        rows = []
        for idx, r in participants_df.iterrows():
            pid = parse_int_id(r.get("participant_id"))
            if pid is None:
                continue

            msg_count = None
            if has_text_value(r.get("message_count")):
                msg_count = int(r["message_count"])

            row = (
                pid,
                r.get("display_name"),
                r.get("raw_name"),
                r.get("email_address"),
                r.get("normalized_email"),
                r.get("organization"),
                pd.to_datetime(r.get("first_seen_date"), errors="coerce"),
                pd.to_datetime(r.get("last_seen_date"), errors="coerce"),
                msg_count,
                str(r.get("ingested_at") or ""),
            )
            rows.append(row)

        if not rows:
            metrics["rows_affected"] = 0.0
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
        count = len(rows)
        metrics["rows_affected"] = float(count)
        return count


def load_threads_df(conn, threads_df):
    tracker = get_tracker()
    with tracker.database_op("insert_threads", backend="postgresql") as metrics:
        rows = []
        for idx, r in threads_df.iterrows():
            tid = parse_int_id(r.get("thread_id"))
            if tid is None:
                continue

            subj = r.get("subject")
            if not has_text_value(subj):
                subj = None

            source_thread_id = None
            if has_text_value(r.get("source_thread_id")):
                source_thread_id = r.get("source_thread_id")

            message_count = 0
            if has_text_value(r.get("message_count")):
                message_count = int(r["message_count"])

            participant_count = 0
            if has_text_value(r.get("participant_count")):
                participant_count = int(r["participant_count"])

            max_forward_depth = 1
            if has_text_value(r.get("max_forward_depth")):
                max_forward_depth = int(r["max_forward_depth"])

            row = (
                tid,
                source_thread_id,
                subj,
                pd.to_datetime(r.get("start_date_utc"), errors="coerce", utc=True),
                pd.to_datetime(r.get("end_date_utc"), errors="coerce", utc=True),
                message_count,
                participant_count,
                max_forward_depth,
                r.get("source"),
            )
            rows.append(row)

        if not rows:
            metrics["rows_affected"] = 0.0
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
        count = len(rows)
        metrics["rows_affected"] = float(count)
        return count


def load_message_participants_df(conn, mp_df):
    tracker = get_tracker()
    with tracker.database_op("insert_message_participants", backend="postgresql") as metrics:
        rows = []
        for idx, r in mp_df.iterrows():
            mid = parse_int_id(r.get("message_id"))
            pid = parse_int_id(r.get("participant_id"))
            role = str(r.get("role") or "").strip().lower()
            if mid is None or pid is None or not role:
                continue
            rows.append((mid, pid, role))

        if not rows:
            metrics["rows_affected"] = 0.0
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
        count = len(rows)
        metrics["rows_affected"] = float(count)
        return count


def load_messages_df(conn, eff_df, sender_map):
    tracker = get_tracker()
    with tracker.database_op("insert_messages", backend="postgresql") as metrics:
        rows = []
        skipped = 0
        for idx, r in eff_df.iterrows():
            mid = parse_int_id(r.get("message_id"))
            tid = parse_int_id(r.get("thread_id"))
            if mid is None or tid is None or not has_text_value(r.get("effective_body")):
                skipped += 1
                continue

            clean = r.get("clean_body")
            if has_text_value(clean):
                clean_s = str(clean).strip()
            else:
                clean_s = None

            if has_text_value(r.get("subject")):
                subj = r.get("subject")
            else:
                subj = None

            forward_depth = None
            if has_text_value(r.get("forward_depth")):
                forward_depth = int(r["forward_depth"])

            row = (
                mid,
                str(r.get("source_message_id") or ""),
                tid,
                parse_int_id(r.get("parent_message_id")),
                forward_depth,
                pd.to_datetime(r.get("date_utc"), errors="coerce", utc=True),
                sender_map.get(mid),
                clean_s,
                str(r["effective_body"]).strip(),
                str(r.get("body_source") or ""),
                subj,
                r.get("source"),
            )
            rows.append(row)

        if not rows:
            metrics["rows_affected"] = 0.0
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
        count = len(rows)
        metrics["rows_affected"] = float(count)
        return count


def load_core_relational_tables(
    conn,
    participants_df=None,
    threads_df=None,
    mp_df=None,
    eff_df=None,
):
    sender_map = build_sender_map_from_mp(mp_df)

    participant_count = load_participants_df(conn, participants_df)
    thread_count = load_threads_df(conn, threads_df)
    mp_count = load_message_participants_df(conn, mp_df)
    message_count = load_messages_df(conn, eff_df, sender_map)

    return {
        "participants": participant_count,
        "threads": thread_count,
        "message_participants": mp_count,
        "messages": message_count,
    }
