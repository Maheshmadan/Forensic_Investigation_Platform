from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping, Optional

import pandas as pd

# Matches normalization OUTPUT_COLUMNS + DB extensions
MESSAGE_TABLE_COLUMNS: tuple[str, ...] = (
    "message_id",
    "source_message_id",
    "thread_id",
    "parent_message_id",
    "forward_depth",
    "date_utc",
    "from_email",
    "to_email",
    "cc",
    "bcc",
    "subject",
    "sender_name",
    "receiver_names",
    "owner",
    "clean_body",
    "thread_body",
    "raw_body_combined",
    "raw_data",
    "folder_path",
    "email_type",
    "has_attachment",
    "attachment_count",
    "duplicate_flag",
    "near_duplicate_flag",
    "parse_failure",
    "folder_owner",
    "year",
    "source",
)

MESSAGE_TABLE_DDL = """
CREATE TABLE IF NOT EXISTS message_table (
    message_id TEXT PRIMARY KEY,
    source_message_id TEXT,
    thread_id TEXT,
    parent_message_id TEXT,
    forward_depth BIGINT,
    date_utc TEXT,
    from_email TEXT,
    to_email TEXT,
    cc TEXT,
    bcc TEXT,
    subject TEXT,
    sender_name TEXT,
    receiver_names TEXT,
    owner TEXT,
    clean_body TEXT,
    thread_body TEXT,
    raw_body_combined TEXT,
    raw_data TEXT,
    folder_path TEXT,
    email_type TEXT,
    has_attachment BOOLEAN,
    attachment_count BIGINT,
    duplicate_flag BOOLEAN,
    near_duplicate_flag BOOLEAN,
    parse_failure BOOLEAN,
    folder_owner TEXT,
    year DOUBLE PRECISION,
    source TEXT
);
"""

# Legacy CSV / old ingest column names -> canonical DB columns
LEGACY_CSV_ALIASES: dict[str, str] = {
    "email_id": "source_message_id",
    "email_sender": "from_email",
    "email_to": "to_email",
    "email_cc": "cc",
    "email_bcc": "bcc",
    "email_subject": "subject",
    "email_date": "date_utc",
    "body": "clean_body",
    "receiver_name": "receiver_names",
    "folder": "folder_path",
    "mailbox_owner": "owner",
}

INSERT_SQL = (
    f"INSERT INTO message_table ({', '.join(MESSAGE_TABLE_COLUMNS)}) "
    f"VALUES ({', '.join(['%s'] * len(MESSAGE_TABLE_COLUMNS))}) "
    "ON CONFLICT (message_id) DO NOTHING"
)

# Read paths (timeline, search) expect legacy alias names in result rows.
MESSAGE_TABLE_SELECT_ALIASED = """
    message_id,
    source_message_id AS email_id,
    from_email AS email_sender,
    to_email AS email_to,
    subject AS email_subject,
    date_utc AS email_date,
    clean_body AS body,
    thread_id,
    sender_name,
    receiver_names AS receiver_name,
    folder_path AS folder,
    owner AS mailbox_owner,
    source
"""


def has_canonical_schema(columns: Iterable[str]) -> bool:
    cols = set(columns)
    return "source_message_id" in cols and "from_email" in cols


def _s(val: Any) -> Optional[str]:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    s = str(val).strip()
    return s if s and s.lower() not in ("nan", "none", "na") else None


def _bool(val: Any) -> Optional[bool]:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    t = str(val).strip().lower()
    if t in ("true", "1", "yes"):
        return True
    if t in ("false", "0", "no"):
        return False
    return None


def _int(val: Any) -> Optional[int]:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _float(val: Any) -> Optional[float]:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _date_utc_text(val: Any) -> Optional[str]:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    if hasattr(val, "isoformat"):
        dt = val
        if getattr(dt, "tzinfo", None) is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.isoformat()
    return _s(val)


def _year_from_date(date_text: Optional[str]) -> Optional[float]:
    if not date_text:
        return None
    m = re.match(r"^(\d{4})", str(date_text))
    if m:
        return float(m.group(1))
    return None


def coerce_column(column: str, value: Any) -> Any:
    if column in (
        "forward_depth",
        "attachment_count",
    ):
        return _int(value)
    if column == "year":
        y = _float(value)
        if y is not None:
            return y
        return _year_from_date(_date_utc_text(value) if column != "date_utc" else value)
    if column in (
        "has_attachment",
        "duplicate_flag",
        "near_duplicate_flag",
        "parse_failure",
    ):
        return _bool(value)
    if column == "date_utc":
        return _date_utc_text(value)
    if column in ("raw_data",):
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return None
        if isinstance(value, (dict, list)):
            import json

            return json.dumps(value, ensure_ascii=False)
        return _s(value)
    return _s(value)


def normalize_record_keys(record: Mapping[str, Any]) -> dict[str, Any]:
    """Map legacy CSV/API keys to canonical message_table column names."""
    out: dict[str, Any] = {}
    for key, val in record.items():
        col = LEGACY_CSV_ALIASES.get(key, key)
        if col in MESSAGE_TABLE_COLUMNS:
            out[col] = val
    return out


def row_from_record(
    record: Mapping[str, Any],
    *,
    source: str = "email",
) -> Optional[tuple[Any, ...]]:
    """Build INSERT tuple from a normalized pipeline row or legacy CSV row."""
    data = normalize_record_keys(record)
    mid = _s(data.get("message_id"))
    if not mid:
        return None

    data.setdefault("source_message_id", mid)
    data.setdefault("source", source)
    if not data.get("folder_owner"):
        data["folder_owner"] = data.get("owner")
    if data.get("year") is None:
        data["year"] = _year_from_date(_date_utc_text(data.get("date_utc")))

    return tuple(coerce_column(col, data.get(col)) for col in MESSAGE_TABLE_COLUMNS)


def rows_from_dataframe(df: pd.DataFrame, *, source: str = "email") -> list[tuple[Any, ...]]:
    rows: list[tuple[Any, ...]] = []
    for _, series in df.iterrows():
        row = row_from_record(series.to_dict(), source=source)
        if row is not None:
            rows.append(row)
    return rows


def existing_columns(conn) -> set[str]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT column_name FROM information_schema.columns
            WHERE table_schema = 'public' AND table_name = 'message_table'
            """
        )
        return {r[0] for r in cur.fetchall()}


def _has_message_id_pk(conn) -> bool:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT 1
            FROM pg_constraint c
            JOIN pg_class t ON c.conrelid = t.oid
            WHERE t.relname = 'message_table'
              AND c.contype = 'p'
            LIMIT 1
            """
        )
        return cur.fetchone() is not None


def _ensure_message_id_primary_key(conn) -> None:
    if _has_message_id_pk(conn):
        return
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT COUNT(*) AS n,
                   COUNT(DISTINCT message_id) AS d,
                   COUNT(*) FILTER (WHERE message_id IS NULL OR btrim(message_id) = '') AS nullish
            FROM message_table
            """
        )
        n, distinct, nullish = cur.fetchone()
    if int(nullish or 0) > 0:
        raise RuntimeError(
            "message_table.message_id has NULL/empty values; cannot add PRIMARY KEY for append-only ingest"
        )
    if int(n or 0) > 0 and int(distinct or 0) != int(n or 0):
        raise RuntimeError(
            "message_table has duplicate message_id values; resolve before adding PRIMARY KEY"
        )
    with conn.cursor() as cur:
        cur.execute("ALTER TABLE message_table ADD PRIMARY KEY (message_id)")
    conn.commit()


def ensure_message_table(conn) -> set[str]:
    """Create message_table if missing; add any missing canonical columns."""
    with conn.cursor() as cur:
        cur.execute(MESSAGE_TABLE_DDL)
    conn.commit()

    have = existing_columns(conn)
    type_by_col = {
        "message_id": "TEXT",
        "source_message_id": "TEXT",
        "thread_id": "TEXT",
        "parent_message_id": "TEXT",
        "forward_depth": "BIGINT",
        "date_utc": "TEXT",
        "from_email": "TEXT",
        "to_email": "TEXT",
        "cc": "TEXT",
        "bcc": "TEXT",
        "subject": "TEXT",
        "sender_name": "TEXT",
        "receiver_names": "TEXT",
        "owner": "TEXT",
        "clean_body": "TEXT",
        "thread_body": "TEXT",
        "raw_body_combined": "TEXT",
        "raw_data": "TEXT",
        "folder_path": "TEXT",
        "email_type": "TEXT",
        "has_attachment": "BOOLEAN",
        "attachment_count": "BIGINT",
        "duplicate_flag": "BOOLEAN",
        "near_duplicate_flag": "BOOLEAN",
        "parse_failure": "BOOLEAN",
        "folder_owner": "TEXT",
        "year": "DOUBLE PRECISION",
        "source": "TEXT",
    }
    for col in MESSAGE_TABLE_COLUMNS:
        if col not in have:
            typedef = type_by_col.get(col, "TEXT")
            with conn.cursor() as cur:
                cur.execute(f"ALTER TABLE message_table ADD COLUMN IF NOT EXISTS {col} {typedef}")
            conn.commit()
            have.add(col)
    _ensure_message_id_primary_key(conn)
    return have


def validate_insert_schema(conn) -> list[str]:
    """Return list of missing columns required for INSERT_SQL."""
    have = existing_columns(conn)
    return [c for c in MESSAGE_TABLE_COLUMNS if c not in have]
