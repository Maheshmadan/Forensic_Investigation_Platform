"""Sender search: message_table records by display name or email."""

import logging

import psycopg2.extras

log = logging.getLogger(__name__)


def _sender_patterns(sender):
    """Build LIKE patterns for sender name or email (case-insensitive)."""
    s = sender.strip()
    if not s:
        return []
    patterns = [f"%{s.lower()}%"]
    if "@" in s:
        local = s.split("@", 1)[0].lower()
        if len(local) > 2:
            patterns.append(f"%{local}%")
    # remove duplicates while keeping order
    seen = {}
    result = []
    for p in patterns:
        if p not in seen:
            seen[p] = True
            result.append(p)
    return result


def _sender_match_clause(alias=""):
    """SQL fragment matching sender_name or from_email; returns (sql, pattern params)."""
    if alias:
        prefix = f"{alias}."
    else:
        prefix = ""
    sql = (
        f"(LOWER(COALESCE({prefix}sender_name, '')) LIKE %s "
        f"OR LOWER(COALESCE({prefix}from_email, '')) LIKE %s)"
    )
    return sql, []


def fetch_messages_from_message_table(conn, sender, limit=100):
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
        rows = []
        for r in cur.fetchall():
            rows.append(dict(r))

    return rows, corpus_total


def search_by_sender(conn, sender, limit=100):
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
