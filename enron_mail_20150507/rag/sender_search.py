"""Sender search: message_table records by display name or email."""

from __future__ import annotations

import logging
from typing import Any

import psycopg2.extras

log = logging.getLogger(__name__)


def _sender_patterns(sender: str) -> list[str]:
    """Build LIKE patterns for sender name or email (case-insensitive)."""
    s = sender.strip()
    if not s:
        return []
    patterns = [f"%{s.lower()}%"]
    if "@" in s:
        local = s.split("@", 1)[0].lower()
        if len(local) > 2:
            patterns.append(f"%{local}%")
    return list(dict.fromkeys(patterns))


def _sender_match_clause(alias: str = "") -> tuple[str, list[str]]:
    """SQL fragment matching sender_name or from_email; returns (sql, pattern params)."""
    prefix = f"{alias}." if alias else ""
    return (
        f"(LOWER(COALESCE({prefix}sender_name, '')) LIKE %s "
        f"OR LOWER(COALESCE({prefix}from_email, '')) LIKE %s)",
        [],
    )


def fetch_messages_from_message_table(
    conn,
    sender: str,
    *,
    limit: int = 100,
) -> tuple[list[dict[str, Any]], int]:
    """
    Return full message_table rows matching sender_name or from_email.
    """
    sender = sender.strip()
    patterns = _sender_patterns(sender)
    if not patterns:
        return [], 0

    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute("SELECT COUNT(*) AS n FROM message_table")
        corpus_total = int(cur.fetchone()["n"])

    pat = patterns[0]
    sender_sql, _ = _sender_match_clause()
    sql = f"""
        SELECT *
        FROM message_table
        WHERE {sender_sql}
        ORDER BY date_utc DESC NULLS LAST
        LIMIT %s
    """
    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute(sql, [pat, pat, limit])
        rows = [dict(r) for r in cur.fetchall()]

    return rows, corpus_total


def search_by_sender(conn, sender: str, *, limit: int = 100) -> dict[str, Any]:
    """
    Sender search: query message_table by display name or email (partial match).
    """
    sender = (sender or "").strip()
    if not sender:
        raise ValueError("sender (or sender_name) is required")

    messages, corpus_total = fetch_messages_from_message_table(conn, sender, limit=limit)

    return {
        "sender": sender,
        "search_mode": "message_table",
        "messages": messages,
        "message_count": len(messages),
        "messages_searched": corpus_total,
    }
