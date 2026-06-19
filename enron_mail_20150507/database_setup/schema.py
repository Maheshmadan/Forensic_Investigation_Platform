
import logging
import os
from pathlib import Path

import psycopg2
from psycopg2 import OperationalError, sql

log = logging.getLogger(__name__)

EMBEDDING_DIM = 384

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

CORE_TABLES_DDL = """
CREATE TABLE IF NOT EXISTS participants (
 participant_id INTEGER PRIMARY KEY,
 display_name TEXT,
 raw_name TEXT,
 email_address TEXT,
 normalized_email TEXT,
 organization TEXT,
 first_seen_date TIMESTAMP,
 last_seen_date TIMESTAMP,
 message_count INTEGER,
 ingested_at TEXT
);

CREATE TABLE IF NOT EXISTS threads (
 thread_id INTEGER PRIMARY KEY,
 source_thread_id TEXT,
 subject TEXT,
 start_date_utc TIMESTAMP,
 end_date_utc TIMESTAMP,
 message_count INTEGER,
 participant_count INTEGER,
 max_forward_depth INTEGER,
 source TEXT
);

CREATE TABLE IF NOT EXISTS messages (
 message_id INTEGER PRIMARY KEY,
 source_message_id TEXT,
 thread_id INTEGER REFERENCES threads(thread_id),
 parent_message_id INTEGER,
 forward_depth INTEGER,
 date_utc TIMESTAMP,
 sender_id INTEGER REFERENCES participants(participant_id),
 clean_body TEXT,
 effective_body TEXT,
 body_source TEXT,
 subject TEXT,
 source TEXT,
 attachment_id TEXT
);

CREATE TABLE IF NOT EXISTS message_participants (
 message_id INTEGER NOT NULL,
 participant_id INTEGER NOT NULL,
 role TEXT NOT NULL,
 PRIMARY KEY (message_id, participant_id, role)
);

CREATE TABLE IF NOT EXISTS attachment_table (
 attachment_id TEXT PRIMARY KEY,
 email_id TEXT,
 source_message_id TEXT,
 message_id_int INTEGER,
 attachment_name TEXT,
 pdf_filename TEXT,
 pdf_path TEXT,
 attachment_label TEXT,
 attachment_hint TEXT,
 sender TEXT,
 receiver TEXT,
 date TIMESTAMP,
 subject TEXT,
 short_attachment_description TEXT
);

CREATE TABLE IF NOT EXISTS attachments (
 attachment_id TEXT PRIMARY KEY,
 message_id INTEGER,
 source_message_id TEXT,
 attachment_name TEXT,
 pdf_filename TEXT,
 pdf_path TEXT,
 attachment_label TEXT,
 attachment_hint TEXT,
 sender TEXT,
 receiver TEXT,
 date TIMESTAMP,
 subject TEXT,
 short_attachment_description TEXT
);

CREATE INDEX IF NOT EXISTS idx_messages_thread ON messages(thread_id);
CREATE INDEX IF NOT EXISTS idx_messages_date ON messages(date_utc);
CREATE INDEX IF NOT EXISTS idx_messages_source_msg ON messages(source_message_id);
CREATE INDEX IF NOT EXISTS idx_mp_message ON message_participants(message_id);
CREATE INDEX IF NOT EXISTS idx_attachment_message_int ON attachment_table(message_id_int);
CREATE INDEX IF NOT EXISTS idx_attachment_source_msg ON attachment_table(source_message_id);
"""

EMBEDDINGS_DDL = f"""
CREATE TABLE IF NOT EXISTS embeddings (
 embedding_id SERIAL PRIMARY KEY,
 thread_id INTEGER NOT NULL REFERENCES threads(thread_id),
 chunk_index INTEGER NOT NULL DEFAULT 1,
 message_ids_in_chunk INTEGER[] NOT NULL,
 chunk_text TEXT NOT NULL,
 token_count INTEGER,
 embedding vector({EMBEDDING_DIM}),
 embedding_model VARCHAR(100),
 created_at TIMESTAMP DEFAULT NOW()
);
"""

EMBEDDINGS_TEXT_DDL = """
CREATE TABLE IF NOT EXISTS embeddings (
 embedding_id SERIAL PRIMARY KEY,
 thread_id INTEGER NOT NULL REFERENCES threads(thread_id),
 chunk_index INTEGER NOT NULL DEFAULT 1,
 message_ids_in_chunk INTEGER[] NOT NULL,
 chunk_text TEXT NOT NULL,
 token_count INTEGER,
 embedding TEXT,
 embedding_model VARCHAR(100),
 created_at TIMESTAMP DEFAULT NOW()
);
"""

TRIAGE_DDL = """
CREATE TABLE IF NOT EXISTS triage (
 message_id TEXT PRIMARY KEY,
 thread_id TEXT NOT NULL,
 source_message_id TEXT,
 message_id_int INTEGER,
 thread_id_int INTEGER,
 effective_body TEXT,
 effective_body_source TEXT,
 triage_label TEXT,
 priority_score DOUBLE PRECISION,
 keyword_score DOUBLE PRECISION,
 key_person_flag INTEGER DEFAULT 0,
 time_proximity_score DOUBLE PRECISION,
 frequency_anomaly_score DOUBLE PRECISION,
 duplicate_count INTEGER DEFAULT 0,
 cluster_id TEXT,
 is_cluster_representative BOOLEAN DEFAULT FALSE,
 is_duplicate BOOLEAN DEFAULT FALSE,
 processed_at TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_triage_thread_id_int ON triage(thread_id_int);
CREATE INDEX IF NOT EXISTS idx_triage_thread ON triage(thread_id);
CREATE INDEX IF NOT EXISTS idx_triage_message_id_int ON triage(message_id_int);
CREATE INDEX IF NOT EXISTS idx_triage_cluster ON triage(cluster_id);
CREATE INDEX IF NOT EXISTS idx_triage_label ON triage(triage_label);
"""

ENTITY_TABLES_DDL = """
CREATE TABLE IF NOT EXISTS entities (
 entity_id TEXT PRIMARY KEY,
 entity_type TEXT,
 canonical_name TEXT,
 raw_value TEXT,
 normalized_value TEXT,
 aliases TEXT,
 source_id TEXT,
 thread_id TEXT,
 mention_count INTEGER DEFAULT 1,
 confidence DOUBLE PRECISION,
 char_start INTEGER,
 char_end INTEGER,
 participant_id TEXT,
 is_resolved BOOLEAN DEFAULT FALSE,
 money_numeric DOUBLE PRECISION,
 extracted_at TIMESTAMP
);

CREATE TABLE IF NOT EXISTS cases (
 case_id TEXT PRIMARY KEY,
 case_name TEXT NOT NULL,
 case_category TEXT,
 description TEXT,
 status TEXT,
 allegation_keywords TEXT,
 key_persons TEXT,
 incident_date DATE,
 date_range_start TIMESTAMP,
 date_range_end TIMESTAMP,
 priority TEXT,
 created_by TEXT,
 created_at TIMESTAMP,
 updated_at TIMESTAMP,
 event_progression TEXT
);

CREATE TABLE IF NOT EXISTS events (
 event_id TEXT PRIMARY KEY,
 case_id TEXT,
 event_type TEXT,
 timestamp TIMESTAMP,
 timestamp_start TIMESTAMP,
 timestamp_end TIMESTAMP,
 summary TEXT,
 confidence DOUBLE PRECISION,
 matched_keywords TEXT,
 involved_participants TEXT,
 involved_entity_ids TEXT,
 supporting_evidence_ids TEXT,
 source_table TEXT,
 source_id TEXT,
 related_entity_ids TEXT,
 extracted_at TIMESTAMP
);

CREATE TABLE IF NOT EXISTS evidence_links (
 evidence_id TEXT PRIMARY KEY,
 case_id TEXT,
 event_id TEXT,
 source_table TEXT,
 source_id TEXT,
 snippet TEXT,
 relevance_score DOUBLE PRECISION,
 entity_id TEXT,
 thread_id TEXT,
 attachment_id TEXT,
 relevance_reason TEXT,
 added_by TEXT,
 created_at TIMESTAMP
);

CREATE TABLE IF NOT EXISTS analyst_notes (
 note_id TEXT PRIMARY KEY,
 case_id TEXT,
 analyst_id TEXT,
 chapter_num INTEGER,
 chapter_label TEXT,
 note_text TEXT,
 linked_event_id TEXT,
 linked_evidence_id TEXT,
 note_type TEXT,
 created_by TEXT,
 created_at TIMESTAMP,
 is_privileged BOOLEAN DEFAULT FALSE
);
"""

CASE_EVENTS_DDL = """
CREATE TABLE IF NOT EXISTS case_events (
 case_id TEXT NOT NULL,
 event_id TEXT NOT NULL,
 sequence_position INTEGER,
 event_timestamp TIMESTAMP,
 source_message_id TEXT,
 added_at TIMESTAMP,
 PRIMARY KEY (case_id, event_id)
);
"""

ANALYST_FEEDBACK_DDL = """
CREATE TABLE IF NOT EXISTS analyst_feedback (
 feedback_id SERIAL PRIMARY KEY,
 message_id TEXT,
 query_text TEXT,
 label TEXT,
 relevance DOUBLE PRECISION,
 feedback_type TEXT,
 created_at TIMESTAMP DEFAULT NOW()
);
"""

PIPELINE_RUNS_DDL = """
CREATE TABLE IF NOT EXISTS pipeline_runs (
 run_id SERIAL PRIMARY KEY,
 stage TEXT NOT NULL,
 status TEXT NOT NULL DEFAULT 'success',
 params JSONB,
 metrics JSONB,
 duration_sec DOUBLE PRECISION,
 started_at TIMESTAMP DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_pipeline_runs_stage ON pipeline_runs(stage);
"""

MESSAGE_TABLE_COLUMN_TYPES = {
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

TRIAGE_COLUMN_TYPES = {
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

CORE_MIGRATIONS = (
    ("messages", "attachment_id", "TEXT"),
    ("attachment_table", "message_id_int", "INTEGER"),
    ("attachment_table", "pdf_filename", "TEXT"),
    ("attachment_table", "pdf_path", "TEXT"),
    ("attachment_table", "source_message_id", "TEXT"),
)


def _target_connectable(cfg):
    try:
        conn = psycopg2.connect(**cfg)
    except OperationalError as exc:
        msg = str(exc).lower()
        if "does not exist" in msg or "unknown database" in msg:
            return False
        raise
    else:
        conn.close()
        return True


def ensure_database_exists():
    """Create the configured PostgreSQL database if it is missing."""
    from utils.database import get_db_config

    cfg = get_db_config()
    if _target_connectable(cfg):
        return False

    target_db = cfg["dbname"]
    maintenance_db = os.getenv("DB_MAINTENANCE_DB", "postgres")
    admin_cfg = dict(cfg)
    admin_cfg["dbname"] = maintenance_db
    conn = psycopg2.connect(**admin_cfg)
    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT 1 FROM pg_database WHERE datname = %s", (target_db,))
            if cur.fetchone():
                return False
            cur.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(target_db)))
            log.info("Created PostgreSQL database %s", target_db)
            return True
    finally:
        conn.close()


def _execute_statements(conn, statements):
    with conn.cursor() as cur:
        for stmt in statements.split(";"):
            s = stmt.strip()
            if s:
                cur.execute(s)
    conn.commit()


def run_sql_file(conn, path, ignore_errors=False):
    sql_text = path.read_text(encoding="utf-8", errors="replace")
    statements = []
    for part in sql_text.split(";"):
        s = part.strip()
        if s and not s.startswith("--"):
            statements.append(s)
    with conn.cursor() as cur:
        for stmt in statements:
            try:
                cur.execute(stmt)
            except Exception as exc:
                conn.rollback()
                if ignore_errors:
                    log.warning("Skipped SQL statement (%s): %s...", type(exc).__name__, stmt[:60])
                    continue
                raise
        conn.commit()
    log.info("Ran SQL file: %s (%d statements)", path.name, len(statements))


def ensure_pgvector(conn):
    try:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        conn.commit()
        ok = pgvector_enabled(conn)
        if ok:
            log.info("pgvector extension ready")
        return ok
    except Exception as exc:
        conn.rollback()
        log.warning("pgvector extension not available (RAG vector search needs it): %s", exc)
        return False


def pgvector_enabled(conn):
    with conn.cursor() as cur:
        cur.execute("SELECT EXISTS(SELECT 1 FROM pg_extension WHERE extname = 'vector');")
        row = cur.fetchone()
    if row:
        return bool(row[0])
    return False


def _columns(conn, table):
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT column_name FROM information_schema.columns
            WHERE table_schema = 'public' AND table_name = %s
            """,
            (table,),
        )
        rows = cur.fetchall()
    result = set()
    for row in rows:
        result.add(row[0])
    return result


def _column_exists(cur, table, column):
    cur.execute(
        """
        SELECT 1 FROM information_schema.columns
        WHERE table_schema = 'public' AND table_name = %s AND column_name = %s
        """,
        (table, column),
    )
    return cur.fetchone() is not None


def _has_message_id_pk(conn):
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


def _ensure_message_id_primary_key(conn):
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


def ensure_message_table(conn):
    from utils.message_table import MESSAGE_TABLE_COLUMNS

    _execute_statements(conn, MESSAGE_TABLE_DDL)
    have = _columns(conn, "message_table")
    with conn.cursor() as cur:
        for col in MESSAGE_TABLE_COLUMNS:
            if col not in have:
                cur.execute(
                    sql.SQL("ALTER TABLE message_table ADD COLUMN IF NOT EXISTS {} {}").format(
                        sql.Identifier(col),
                        sql.SQL(MESSAGE_TABLE_COLUMN_TYPES.get(col, "TEXT")),
                    )
                )
                have.add(col)
    conn.commit()
    _ensure_message_id_primary_key(conn)
    return have


def ensure_core_tables(conn):
    _execute_statements(conn, CORE_TABLES_DDL)


def ensure_core_migrations(conn):
    ensure_core_tables(conn)
    with conn.cursor() as cur:
        for table, col, typedef in CORE_MIGRATIONS:
            if not _column_exists(cur, table, col):
                cur.execute(
                    sql.SQL("ALTER TABLE {} ADD COLUMN {} {}").format(
                        sql.Identifier(table),
                        sql.Identifier(col),
                        sql.SQL(typedef),
                    )
                )
                log.info("Added %s.%s", table, col)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_attachment_message_int ON attachment_table(message_id_int)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_attachment_source_msg ON attachment_table(source_message_id)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_messages_source_msg ON messages(source_message_id)")
    conn.commit()


def embedding_column_type(conn):
    with conn.cursor() as cur:
        cur.execute(
            "SELECT udt_name FROM information_schema.columns "
            "WHERE table_name = 'embeddings' AND column_name = 'embedding'"
        )
        row = cur.fetchone()
    if row:
        return row[0]
    return "text"


def ensure_embedding_vector_column(conn):
    col_type = embedding_column_type(conn)
    if col_type == "vector":
        return True
    try:
        with conn.cursor() as cur:
            cur.execute(
                "ALTER TABLE embeddings "
                "ALTER COLUMN embedding TYPE vector(%s) "
                "USING embedding::vector" % EMBEDDING_DIM
            )
        conn.commit()
        create_vector_index(conn)
        return True
    except Exception as exc:
        conn.rollback()
        log.warning("Embeddings column remains %s; vector search may cast at query time: %s", col_type, exc)
        return False


def ensure_embeddings_table(conn):
    vector_ready = ensure_pgvector(conn)
    ensure_core_tables(conn)
    with conn.cursor() as cur:
        if vector_ready:
            cur.execute(EMBEDDINGS_DDL)
        else:
            cur.execute(EMBEDDINGS_TEXT_DDL)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_embeddings_thread ON embeddings(thread_id);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_embeddings_model ON embeddings(embedding_model);")
    conn.commit()
    if vector_ready:
        ensure_embedding_vector_column(conn)
    try:
        with conn.cursor() as cur:
            cur.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS uq_embeddings_thread_chunk "
                "ON embeddings(thread_id, chunk_index);"
            )
        conn.commit()
    except Exception as exc:
        conn.rollback()
        log.warning("Skipped unique index on embeddings (legacy duplicates?): %s", exc)


def create_vector_index(conn):
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM embeddings WHERE embedding IS NOT NULL;")
        n = cur.fetchone()[0]
    if n < 100:
        log.info("Skipping vector index; only %d embedding rows", n)
        return

    lists = min(100, max(10, n // 100))
    attempts = (
        (
            "ivfflat",
            "CREATE INDEX IF NOT EXISTS idx_embeddings_vector ON embeddings "
            "USING ivfflat (embedding vector_cosine_ops) WITH (lists = %d);" % lists,
        ),
        (
            "hnsw",
            "CREATE INDEX IF NOT EXISTS idx_embeddings_vector ON embeddings "
            "USING hnsw (embedding vector_cosine_ops);",
        ),
    )
    for method, create_sql in attempts:
        try:
            with conn.cursor() as cur:
                cur.execute(create_sql)
            conn.commit()
            log.info("Vector similarity index ready (%s)", method)
            return
        except Exception as exc:
            conn.rollback()
            log.warning("%s vector index unavailable: %s", method, exc)
    log.warning("No vector index created; queries will use a sequential scan")


def _triage_pk_is_text(conn):
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT data_type FROM information_schema.columns
            WHERE table_schema = 'public' AND table_name = 'triage'
              AND column_name = 'message_id'
            """
        )
        row = cur.fetchone()
    if row is not None and row[0] == "text":
        return True
    return False


def ensure_triage_table(conn, migrate_schema=True):
    _execute_statements(conn, TRIAGE_DDL)
    if migrate_schema and not _triage_pk_is_text(conn):
        log.error(
            "triage.message_id is not TEXT; append-only policy forbids dropping the table. "
            "Migrate manually in a separate maintenance window if required."
        )
        return

    existing = _columns(conn, "triage")
    with conn.cursor() as cur:
        for col, definition in TRIAGE_COLUMN_TYPES.items():
            if col not in existing:
                cur.execute(
                    sql.SQL("ALTER TABLE triage ADD COLUMN IF NOT EXISTS {} {}").format(
                        sql.Identifier(col),
                        sql.SQL(definition),
                    )
                )
        cur.execute("CREATE INDEX IF NOT EXISTS idx_triage_thread_id_int ON triage(thread_id_int)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_triage_message_id_int ON triage(message_id_int)")
    conn.commit()


def ensure_entity_tables(conn):
    _execute_statements(conn, ENTITY_TABLES_DDL + CASE_EVENTS_DDL + ANALYST_FEEDBACK_DDL)


def ensure_pipeline_runs(conn):
    _execute_statements(conn, PIPELINE_RUNS_DDL)


def _apply_optional_schema_files(conn, include_views=True):
    from utils.database import SCHEMA_DIR

    ddl = SCHEMA_DIR / "ddl.sql"
    if ddl.exists():
        sql_text = ddl.read_text(encoding="utf-8", errors="replace")
        sql_text = sql_text.replace("CREATE EXTENSION IF NOT EXISTS vector;", "-- vector skipped")
        statements = []
        for part in sql_text.split(";"):
            s = part.strip()
            if s and not s.startswith("--"):
                statements.append(s)
        with conn.cursor() as cur:
            for stmt in statements:
                try:
                    cur.execute(stmt)
                    conn.commit()
                except Exception as exc:
                    conn.rollback()
                    log.warning("DDL skip: %s | %s...", type(exc).__name__, stmt[:50])
        log.info("DDL applied (non-fatal skips logged)")

    if include_views:
        views = SCHEMA_DIR / "views.sql"
        if views.exists():
            run_sql_file(conn, views, ignore_errors=True)


def ensure_schema(conn=None, include_views=True, create_database=True):
    from utils.database import get_connection

    own_conn = conn is None
    if own_conn and create_database:
        ensure_database_exists()
    if own_conn:
        conn = get_connection()

    try:
        ensure_pgvector(conn)
        _apply_optional_schema_files(conn, include_views=include_views)
        ensure_core_tables(conn)
        ensure_core_migrations(conn)
        ensure_message_table(conn)
        ensure_triage_table(conn)
        ensure_entity_tables(conn)
        ensure_embeddings_table(conn)
        ensure_pipeline_runs(conn)
    finally:
        if own_conn:
            conn.close()
