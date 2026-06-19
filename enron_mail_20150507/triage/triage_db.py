import argparse
import json
import logging
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv

log = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
load_dotenv(_ROOT / ".env")
load_dotenv()

from utils.database import db_cursor, get_connection, get_db_config  # noqa: E402,F401
from database_setup import TRIAGE_DDL, ensure_triage_table as _ensure_triage_table  # noqa: E402
from database_setup.schema import _triage_pk_is_text  # noqa: E402

_CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"

TRIAGE_COLUMNS = """
    t.message_id, t.thread_id, t.triage_label, t.priority_score,
    t.keyword_score, t.key_person_flag, t.time_proximity_score,
    t.frequency_anomaly_score, t.duplicate_count, t.cluster_id,
    t.is_cluster_representative, t.effective_body_source, t.processed_at
"""


def load_config():
    with open(_CONFIG_PATH, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    db = get_db_config()
    cfg.update({
        "db_host": db["host"],
        "db_port": db["port"],
        "db_name": db["dbname"],
        "db_user": db["user"],
        "db_password": db["password"],
    })
    return cfg


def ensure_triage_table(conn, migrate_schema=True):
    """Compatibility wrapper; table creation lives in database_setup."""
    _ensure_triage_table(conn, migrate_schema=migrate_schema)


def print_triage_schema(conn):
    with db_cursor(conn) as cur:
        cur.execute(
            """
            SELECT column_name, data_type
            FROM information_schema.columns
            WHERE table_schema = 'public' AND table_name = 'triage'
            ORDER BY ordinal_position
            """
        )
        rows = cur.fetchall()
        for row in rows:
            print(f"  {row['column_name']}: {row['data_type']}")


def project_root(cfg=None):
    from utils.database import project_root as db_project_root

    if cfg is None:
        c = load_config()
    else:
        c = cfg
    if c.get("project_root"):
        return Path(c["project_root"])
    return db_project_root()


def effective_body_csv_path(cfg=None):
    if cfg is None:
        c = load_config()
    else:
        c = cfg
    root = project_root(c)
    name = c.get("effective_body_csv", "effective_body.csv")
    return root / name


def print_rows(rows, truncate_body=0):
    if not rows:
        print("(no rows)")
        return
    for r in rows:
        row = dict(r)
        if truncate_body and row.get("effective_body"):
            body = str(row["effective_body"])
            if len(body) > truncate_body:
                row["effective_body"] = body[:truncate_body] + "..."
            else:
                row["effective_body"] = body
        print(json.dumps(row, default=str, ensure_ascii=False))


def cmd_summary(conn):
    with db_cursor(conn) as cur:
        cur.execute("SELECT COUNT(*) AS total FROM triage")
        total = cur.fetchone()["total"]
        cur.execute(
            """
            SELECT triage_label, COUNT(*) AS n
            FROM triage GROUP BY triage_label ORDER BY n DESC
            """
        )
        labels = []
        for r in cur.fetchall():
            labels.append(dict(r))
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


def cmd_top_priority(conn, limit):
    sql = f"""
        SELECT {TRIAGE_COLUMNS}
        FROM triage t
        WHERE t.priority_score IS NOT NULL
        ORDER BY t.priority_score DESC
        LIMIT %s
    """
    with db_cursor(conn) as cur:
        cur.execute(sql, (limit,))
        rows = []
        for r in cur.fetchall():
            rows.append(dict(r))
        print_rows(rows)


def cmd_by_label(conn, label, limit):
    sql = f"""
        SELECT {TRIAGE_COLUMNS}, LEFT(t.effective_body, 200) AS body_preview
        FROM triage t
        WHERE t.triage_label = %s
        ORDER BY t.priority_score DESC NULLS LAST
        LIMIT %s
    """
    with db_cursor(conn) as cur:
        cur.execute(sql, (label, limit))
        rows = []
        for r in cur.fetchall():
            rows.append(dict(r))
        print_rows(rows)


def cmd_by_message(conn, message_id):
    sql = f"""
        SELECT {TRIAGE_COLUMNS}, t.effective_body
        FROM triage t
        WHERE t.message_id = %s
    """
    with db_cursor(conn) as cur:
        cur.execute(sql, (message_id,))
        rows = []
        for r in cur.fetchall():
            rows.append(dict(r))
        print_rows(rows, truncate_body=500)


def cmd_by_cluster(conn, cluster_id):
    sql = f"""
        SELECT {TRIAGE_COLUMNS}, LEFT(t.effective_body, 200) AS body_preview
        FROM triage t
        WHERE t.cluster_id = %s
        ORDER BY t.is_cluster_representative DESC, t.priority_score DESC
    """
    with db_cursor(conn) as cur:
        cur.execute(sql, (cluster_id,))
        rows = []
        for r in cur.fetchall():
            rows.append(dict(r))
        print_rows(rows)


def main():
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


if __name__ == "__main__":
    main()
