import re
from datetime import datetime, timezone

import pandas as pd

# Matches normalization OUTPUT_COLUMNS + DB extensions
MESSAGE_TABLE_COLUMNS = (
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

# Legacy CSV / old ingest column names -> canonical DB columns
LEGACY_CSV_ALIASES = {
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


def has_canonical_schema(columns):
    cols = set(columns)
    if "source_message_id" not in cols:
        return False
    if "from_email" not in cols:
        return False
    return True


def _s(val):
    if val is None:
        return None
    if isinstance(val, float) and pd.isna(val):
        return None
    s = str(val).strip()
    if not s:
        return None
    low = s.lower()
    if low in ("nan", "none", "na"):
        return None
    return s


def _bool(val):
    if val is None:
        return None
    if isinstance(val, float) and pd.isna(val):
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


def _int(val):
    if val is None:
        return None
    if isinstance(val, float) and pd.isna(val):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _float(val):
    if val is None:
        return None
    if isinstance(val, float) and pd.isna(val):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _date_utc_text(val):
    if val is None:
        return None
    if isinstance(val, float) and pd.isna(val):
        return None
    if hasattr(val, "isoformat"):
        dt = val
        tz = getattr(dt, "tzinfo", None)
        if tz is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.isoformat()
    return _s(val)


def _year_from_date(date_text):
    if not date_text:
        return None
    m = re.match(r"^(\d{4})", str(date_text))
    if m:
        return float(m.group(1))
    return None


def coerce_column(column, value):
    if column in ("forward_depth", "attachment_count"):
        return _int(value)
    if column == "year":
        y = _float(value)
        if y is not None:
            return y
        if column != "date_utc":
            date_text = _date_utc_text(value)
        else:
            date_text = value
        return _year_from_date(date_text)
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
        if value is None:
            return None
        if isinstance(value, float) and pd.isna(value):
            return None
        if isinstance(value, (dict, list)):
            import json

            return json.dumps(value, ensure_ascii=False)
        return _s(value)
    return _s(value)


def normalize_record_keys(record):
    """Map legacy CSV/API keys to canonical message_table column names."""
    out = {}
    for key, val in record.items():
        if key in LEGACY_CSV_ALIASES:
            col = LEGACY_CSV_ALIASES[key]
        else:
            col = key
        if col in MESSAGE_TABLE_COLUMNS:
            out[col] = val
    return out


def row_from_record(record, source="email"):
    """Build INSERT tuple from a normalized pipeline row or legacy CSV row."""
    data = normalize_record_keys(record)
    mid = _s(data.get("message_id"))
    if not mid:
        return None

    if "source_message_id" not in data:
        data["source_message_id"] = mid
    if "source" not in data:
        data["source"] = source
    if not data.get("folder_owner"):
        data["folder_owner"] = data.get("owner")
    if data.get("year") is None:
        date_val = data.get("date_utc")
        date_text = _date_utc_text(date_val)
        data["year"] = _year_from_date(date_text)

    values = []
    for col in MESSAGE_TABLE_COLUMNS:
        val = data.get(col)
        coerced = coerce_column(col, val)
        values.append(coerced)
    return tuple(values)


def rows_from_dataframe(df, source="email"):
    rows = []
    for _, series in df.iterrows():
        record = series.to_dict()
        row = row_from_record(record, source=source)
        if row is not None:
            rows.append(row)
    return rows


def existing_columns(conn):
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT column_name FROM information_schema.columns
            WHERE table_schema = 'public' AND table_name = 'message_table'
            """
        )
        result = set()
        for r in cur.fetchall():
            result.add(r[0])
        return result


def validate_insert_schema(conn):
    """Return list of missing columns required for INSERT_SQL."""
    have = existing_columns(conn)
    missing = []
    for c in MESSAGE_TABLE_COLUMNS:
        if c not in have:
            missing.append(c)
    return missing
