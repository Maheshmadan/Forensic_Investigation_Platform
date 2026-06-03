"""Validate message_table schema and a dry-run insert tuple shape."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from database import get_connection
from schema.message_table import (
    INSERT_SQL,
    MESSAGE_TABLE_COLUMNS,
    ensure_message_table,
    row_from_record,
    validate_insert_schema,
)


def main() -> int:
    conn = get_connection()
    try:
        ensure_message_table(conn)
        missing = validate_insert_schema(conn)
        if missing:
            print("FAIL missing columns:", missing)
            return 1

        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT column_name, data_type, is_nullable
                FROM information_schema.columns
                WHERE table_schema = 'public' AND table_name = 'message_table'
                ORDER BY ordinal_position
                """
            )
            cols = cur.fetchall()

        print("message_table columns (%d):" % len(cols))
        for name, dtype, nullable in cols:
            print(f"  {name}: {dtype} nullable={nullable}")

        sample = row_from_record(
            {
                "message_id": "INGEST_TEST_001",
                "source_message_id": "INGEST_TEST_001",
                "from_email": "test@enron.com",
                "to_email": "peer@enron.com",
                "subject": "schema validation",
                "date_utc": "2001-01-01T00:00:00+00:00",
                "clean_body": "validation body",
            },
            source="email",
        )
        if sample is None or len(sample) != len(MESSAGE_TABLE_COLUMNS):
            print("FAIL row tuple length", len(sample) if sample else None, "expected", len(MESSAGE_TABLE_COLUMNS))
            return 1

        print("INSERT_SQL placeholders:", INSERT_SQL.count("%s"))
        print("OK schema aligned with", len(MESSAGE_TABLE_COLUMNS), "insert columns")
        return 0
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
