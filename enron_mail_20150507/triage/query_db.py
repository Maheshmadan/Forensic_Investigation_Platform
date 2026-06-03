
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_TRIAGE = Path(__file__).resolve().parent
if str(_TRIAGE) not in sys.path:
    sys.path.insert(0, str(_TRIAGE))

from triage_db import db_cursor, get_connection  # noqa: E402

TRIAGE_COLUMNS = """
    t.message_id, t.thread_id, t.triage_label, t.priority_score,
    t.keyword_score, t.key_person_flag, t.time_proximity_score,
    t.frequency_anomaly_score, t.duplicate_count, t.cluster_id,
    t.is_cluster_representative, t.effective_body_source, t.processed_at
"""


def print_rows(rows: list[dict], truncate_body: int = 0) -> None:
    if not rows:
        print("(no rows)")
        return
    for r in rows:
        row = dict(r)
        if truncate_body and row.get("effective_body"):
            body = str(row["effective_body"])
            row["effective_body"] = body[:truncate_body] + ("..." if len(body) > truncate_body else "")
        print(json.dumps(row, default=str, ensure_ascii=False))


def cmd_summary(conn) -> None:
    with db_cursor(conn) as cur:
        cur.execute("SELECT COUNT(*) AS total FROM triage")
        total = cur.fetchone()["total"]
        cur.execute(
            """
            SELECT triage_label, COUNT(*) AS n
            FROM triage GROUP BY triage_label ORDER BY n DESC
            """
        )
        labels = [dict(r) for r in cur.fetchall()]
        cur.execute("SELECT COUNT(*) AS n FROM triage WHERE cluster_id IS NOT NULL")
        clustered = cur.fetchone()["n"]
        cur.execute(
            "SELECT COUNT(*) AS n FROM triage WHERE is_cluster_representative = TRUE"
        )
        reps = cur.fetchone()["n"]
    print(f"Total triage rows: {total}")
    print("Labels:", labels)
    print(f"Rows in duplicate clusters: {clustered}")
    print(f"Cluster representatives: {reps}")


def cmd_top_priority(conn, limit: int) -> None:
    sql = f"""
        SELECT {TRIAGE_COLUMNS}
        FROM triage t
        WHERE t.priority_score IS NOT NULL
        ORDER BY t.priority_score DESC
        LIMIT %s
    """
    with db_cursor(conn) as cur:
        cur.execute(sql, (limit,))
        print_rows([dict(r) for r in cur.fetchall()])


def cmd_by_label(conn, label: str, limit: int) -> None:
    sql = f"""
        SELECT {TRIAGE_COLUMNS}, LEFT(t.effective_body, 200) AS body_preview
        FROM triage t
        WHERE t.triage_label = %s
        ORDER BY t.priority_score DESC NULLS LAST
        LIMIT %s
    """
    with db_cursor(conn) as cur:
        cur.execute(sql, (label, limit))
        print_rows([dict(r) for r in cur.fetchall()])


def cmd_by_message(conn, message_id: int) -> None:
    sql = f"""
        SELECT {TRIAGE_COLUMNS}, t.effective_body
        FROM triage t
        WHERE t.message_id = %s
    """
    with db_cursor(conn) as cur:
        cur.execute(sql, (message_id,))
        print_rows([dict(r) for r in cur.fetchall()], truncate_body=500)


def cmd_by_cluster(conn, cluster_id: str) -> None:
    sql = f"""
        SELECT {TRIAGE_COLUMNS}, LEFT(t.effective_body, 200) AS body_preview
        FROM triage t
        WHERE t.cluster_id = %s
        ORDER BY t.is_cluster_representative DESC, t.priority_score DESC
    """
    with db_cursor(conn) as cur:
        cur.execute(sql, (cluster_id,))
        print_rows([dict(r) for r in cur.fetchall()])


def main() -> None:
    p = argparse.ArgumentParser(description="Query forensic_data triage table")
    p.add_argument("--summary", action="store_true", help="Counts by label and cluster")
    p.add_argument("--label", type=str, help="Filter by triage_label")
    p.add_argument("--message-id", type=int, help="Single message_id")
    p.add_argument("--cluster", type=str, help="All rows in cluster_id")
    p.add_argument("--top-priority", type=int, metavar="N", help="Top N by priority_score")
    p.add_argument("--limit", type=int, default=20, help="Row limit for --label (default 20)")
    args = p.parse_args()

    if not any([args.summary, args.label, args.message_id, args.cluster, args.top_priority]):
        p.print_help()
        return

    conn = get_connection()
    try:
        if args.summary:
            cmd_summary(conn)
        if args.top_priority:
            cmd_top_priority(conn, args.top_priority)
        if args.label:
            cmd_by_label(conn, args.label, args.limit)
        if args.message_id is not None:
            cmd_by_message(conn, args.message_id)
        if args.cluster:
            cmd_by_cluster(conn, args.cluster)
    finally:
        conn.close()

