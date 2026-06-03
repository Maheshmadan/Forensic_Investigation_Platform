"""Idempotent column migrations for core tables."""

from __future__ import annotations

import logging

log = logging.getLogger(__name__)


def _column_exists(cur, table: str, column: str) -> bool:
    cur.execute(
        """
        SELECT 1 FROM information_schema.columns
        WHERE table_schema = 'public' AND table_name = %s AND column_name = %s
        """,
        (table, column),
    )
    return cur.fetchone() is not None


def ensure_core_migrations(conn) -> None:
    alters = [
        ("messages", "attachment_id", "TEXT"),
        ("attachment_table", "message_id_int", "INTEGER"),
        ("attachment_table", "pdf_filename", "TEXT"),
        ("attachment_table", "pdf_path", "TEXT"),
        ("attachment_table", "source_message_id", "TEXT"),
    ]
    with conn.cursor() as cur:
        for table, col, typedef in alters:
            if not _column_exists(cur, table, col):
                cur.execute(f"ALTER TABLE {table} ADD COLUMN {col} {typedef}")
                log.info("Added %s.%s", table, col)
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_attachment_message_int "
            "ON attachment_table(message_id_int)"
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_attachment_source_msg "
            "ON attachment_table(source_message_id)"
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_messages_source_msg "
            "ON messages(source_message_id)"
        )
    conn.commit()
