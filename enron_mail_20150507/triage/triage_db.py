from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

log = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
load_dotenv(_ROOT / ".env")
load_dotenv()

from database import db_cursor, get_connection, get_db_config  # noqa: E402,F401

_CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"


def load_config() -> dict[str, Any]:
    with open(_CONFIG_PATH, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["db_password"] = os.getenv("DB_PASSWORD", os.getenv("POSTGRES_PASSWORD", ""))
    cfg["db_host"] = os.getenv("DB_HOST", cfg.get("db_host", "127.0.0.1"))
    cfg["db_port"] = os.getenv("DB_PORT", cfg.get("db_port", "5432"))
    cfg["db_name"] = os.getenv("DB_NAME", cfg.get("db_name", "forensic_data"))
    cfg["db_user"] = os.getenv("DB_USER", cfg.get("db_user", "postgres"))
    return cfg


# message_id / thread_id = CSV source strings (MSG0003, THR0002)
# message_id_int / thread_id_int = joins to messages & embeddings tables
TRIAGE_DDL = """
CREATE TABLE IF NOT EXISTS triage (
    message_id              TEXT PRIMARY KEY,
    thread_id               TEXT NOT NULL,
    source_message_id       TEXT,
    message_id_int          INTEGER,
    thread_id_int           INTEGER NOT NULL,
    effective_body          TEXT,
    effective_body_source   TEXT,
    triage_label            TEXT,
    priority_score          DOUBLE PRECISION,
    keyword_score           DOUBLE PRECISION,
    key_person_flag         INTEGER DEFAULT 0,
    time_proximity_score    DOUBLE PRECISION,
    frequency_anomaly_score DOUBLE PRECISION,
    duplicate_count         INTEGER DEFAULT 0,
    cluster_id              TEXT,
    is_cluster_representative BOOLEAN DEFAULT FALSE,
    is_duplicate            BOOLEAN DEFAULT FALSE,
    processed_at            TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_triage_thread_id_int ON triage(thread_id_int);
CREATE INDEX IF NOT EXISTS idx_triage_thread ON triage(thread_id);
CREATE INDEX IF NOT EXISTS idx_triage_message_id_int ON triage(message_id_int);
CREATE INDEX IF NOT EXISTS idx_triage_cluster ON triage(cluster_id);
CREATE INDEX IF NOT EXISTS idx_triage_label ON triage(triage_label);
"""


def _triage_pk_is_text(conn) -> bool:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT data_type FROM information_schema.columns
            WHERE table_schema = 'public' AND table_name = 'triage'
              AND column_name = 'message_id'
            """
        )
        row = cur.fetchone()
    return row is not None and row[0] == "text"


def ensure_triage_table(conn, *, migrate_schema: bool = True) -> None:
    """Create triage if missing and add new columns. Never DROP or TRUNCATE."""
    with conn.cursor() as cur:
        cur.execute(TRIAGE_DDL)
    conn.commit()

    if migrate_schema and not _triage_pk_is_text(conn):
        log.error(
            "triage.message_id is not TEXT; append-only policy forbids dropping the table. "
            "Migrate manually in a separate maintenance window if required."
        )
        return

    extra: dict[str, str] = {
        "source_message_id": "TEXT",
        "message_id_int": "INTEGER",
        "thread_id_int": "INTEGER",
        "effective_body": "TEXT",
        "effective_body_source": "TEXT",
        "triage_label": "TEXT",
        "priority_score": "DOUBLE PRECISION",
        "keyword_score": "DOUBLE PRECISION",
        "key_person_flag": "INTEGER DEFAULT 0",
        "time_proximity_score": "DOUBLE PRECISION",
        "frequency_anomaly_score": "DOUBLE PRECISION",
        "duplicate_count": "INTEGER DEFAULT 0",
        "cluster_id": "TEXT",
        "is_cluster_representative": "BOOLEAN DEFAULT FALSE",
        "is_duplicate": "BOOLEAN DEFAULT FALSE",
        "processed_at": "TIMESTAMP",
    }
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT column_name FROM information_schema.columns
            WHERE table_schema = 'public' AND table_name = 'triage'
            """
        )
        existing = {r[0] for r in cur.fetchall()}
        for col, definition in extra.items():
            if col not in existing:
                cur.execute(f"ALTER TABLE triage ADD COLUMN IF NOT EXISTS {col} {definition}")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_triage_thread_id_int ON triage(thread_id_int)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_triage_message_id_int ON triage(message_id_int)")
    conn.commit()


def print_triage_schema(conn) -> None:
    with db_cursor(conn) as cur:
        cur.execute(
            """
            SELECT column_name, data_type
            FROM information_schema.columns
            WHERE table_schema = 'public' AND table_name = 'triage'
            ORDER BY ordinal_position
            """
        )
        for row in cur.fetchall():
            print(f"  {row['column_name']}: {row['data_type']}")


def project_root(cfg: dict[str, Any] | None = None) -> Path:
    c = cfg or load_config()
    return Path(c.get("project_root", Path(__file__).resolve().parents[1]))


def effective_body_csv_path(cfg: dict[str, Any] | None = None) -> Path:
    c = cfg or load_config()
    root = project_root(c)
    name = c.get("effective_body_csv", "effective_body.csv")
    return root / name
