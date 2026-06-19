import logging
import os
import time
from contextlib import contextmanager
from pathlib import Path

import psycopg2
import psycopg2.extras
from psycopg2 import OperationalError
from psycopg2.pool import ThreadedConnectionPool
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
load_dotenv()

SCHEMA_DIR = ROOT / "schema"

_POOL = None
_ENGINE = None


def project_root():
    root_path = os.getenv("PROJECT_ROOT", str(ROOT))
    return Path(root_path)


def get_db_config():
    """Single DB config for the whole platform (ingest, triage, RAG, entities, timeline)."""
    config = {
        "host": os.getenv("DB_HOST", "127.0.0.1"),
        "port": os.getenv("DB_PORT", "5432"),
        "dbname": os.getenv("DB_NAME", "forensic_data"),
        "user": os.getenv("DB_USER", "postgres"),
        "password": os.getenv("DB_PASSWORD", ""),
        "connect_timeout": int(os.getenv("DB_CONNECT_TIMEOUT", "5")),
    }
    return config


def _retry_cfg():
    retries = int(os.getenv("DB_CONNECT_RETRIES", "3"))
    backoff = float(os.getenv("DB_CONNECT_BACKOFF_SEC", "1.0"))
    if retries < 1:
        retries = 1
    if backoff < 0.0:
        backoff = 0.0
    return retries, backoff


def with_retry(fn, *args, **kwargs):
    retries, backoff = _retry_cfg()
    last_exc = None
    for attempt in range(1, retries + 1):
        try:
            result = fn(*args, **kwargs)
            return result
        except OperationalError as exc:
            last_exc = exc
            if attempt == retries:
                break
            wait = backoff * (2 ** (attempt - 1))
            log.warning(
                "DB op failed (attempt %d/%d): %s; retrying in %.1fs",
                attempt,
                retries,
                exc,
                wait,
            )
            time.sleep(wait)
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("with_retry failed without exception")


def get_connection():
    cfg = get_db_config()
    conn = with_retry(psycopg2.connect, **cfg)
    return conn


def connection_pool():
    global _POOL
    if _POOL is None:
        cfg = get_db_config()
        pmin = int(os.getenv("DB_POOL_MIN", "1"))
        pmax = int(os.getenv("DB_POOL_MAX", "10"))

        def _build():
            pool = ThreadedConnectionPool(pmin, pmax, **cfg)
            return pool

        _POOL = with_retry(_build)
        log.info("Initialized DB connection pool (min=%d, max=%d)", pmin, pmax)
    return _POOL


def close_pool():
    global _POOL
    if _POOL is not None:
        _POOL.closeall()
        _POOL = None


@contextmanager
def pooled_connection():
    pool = connection_pool()
    conn = pool.getconn()
    try:
        yield conn
    finally:
        pool.putconn(conn)


@contextmanager
def db_transaction():
    with pooled_connection() as conn:
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise


@contextmanager
def db_session(dict_rows=True):
    with db_transaction() as conn:
        if dict_rows:
            factory = psycopg2.extras.RealDictCursor
        else:
            factory = None
        cur = conn.cursor(cursor_factory=factory)
        try:
            yield cur
        finally:
            cur.close()


def get_engine(fresh=False):
    global _ENGINE
    if _ENGINE is not None and not fresh:
        return _ENGINE
    cfg = get_db_config()
    url = (
        f"postgresql+psycopg2://{cfg['user']}:{cfg['password']}"
        f"@{cfg['host']}:{cfg['port']}/{cfg['dbname']}"
    )
    pmax = int(os.getenv("DB_POOL_MAX", "10"))

    def _build():
        eng = create_engine(
            url,
            pool_pre_ping=True,
            pool_size=pmax,
            max_overflow=max(0, pmax),
            future=True,
        )
        with eng.connect() as conn:
            conn.execute(text("SELECT 1"))
        return eng

    _ENGINE = with_retry(_build)
    return _ENGINE


@contextmanager
def db_cursor(conn, dict_rows=True):
    if dict_rows:
        factory = psycopg2.extras.RealDictCursor
    else:
        factory = None
    cur = conn.cursor(cursor_factory=factory)
    try:
        yield cur
    finally:
        cur.close()


def run_sql_file(conn, path, ignore_errors=False):
    from database_setup import run_sql_file as _run_sql_file

    _run_sql_file(conn, path, ignore_errors=ignore_errors)


def init_schema(conn=None, include_views=True):
    from database_setup import ensure_schema

    ensure_schema(conn, include_views=include_views)


CORE_TABLES = [
    "messages",
    "participants",
    "threads",
    "message_participants",
    "attachment_table",
    "attachments",
    "entities",
    "events",
    "evidence_links",
    "cases",
    "analyst_notes",
    "triage",
    "embeddings",
    "message_table",
]


def table_counts(conn=None, tables=None):
    own_conn = False
    if conn is None:
        own_conn = True
        conn = get_connection()

    counts = {}
    if tables is None:
        tables = CORE_TABLES

    try:
        with db_cursor(conn) as cur:
            for t in tables:
                cur.execute(
                    """
                    SELECT EXISTS (
                        SELECT 1 FROM information_schema.tables
                        WHERE table_schema = 'public' AND table_name = %s
                    )
                    """,
                    (t,),
                )
                exists_row = cur.fetchone()
                table_exists = exists_row["exists"]
                if not table_exists:
                    counts[t] = 0
                    continue
                cur.execute(f"SELECT COUNT(*) AS n FROM {t}")
                count_row = cur.fetchone()
                counts[t] = int(count_row["n"])
    finally:
        if own_conn:
            conn.close()
    return counts


def pgvector_enabled(conn):
    """True if the pgvector extension is installed in this database."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT EXISTS(SELECT 1 FROM pg_extension WHERE extname = 'vector');"
        )
        row = cur.fetchone()
    if row:
        return bool(row[0])
    return False


def pgvector_working(conn):
    """True if pgvector is installed and vector distance queries execute."""
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT EXISTS(SELECT 1 FROM pg_extension WHERE extname = 'vector');"
            )
            row = cur.fetchone()
            if not row or not row[0]:
                return False
            cur.execute("SELECT '[1,2,3]'::vector <=> '[1,2,4]'::vector")
            cur.fetchone()
        return True
    except Exception:
        return False


def ensure_pgvector(conn=None):
    """Create pgvector extension if the server supports it."""
    from database_setup import ensure_pgvector as _ensure_pgvector

    own = False
    if conn is None:
        own = True
        conn = get_connection()
    try:
        result = _ensure_pgvector(conn)
        return result
    finally:
        if own:
            conn.close()


def health_check():
    """Live probe: open a fresh connection, ping the DB, and run a pgvector query."""
    cfg = get_db_config()
    safe_config = {k: v for k, v in cfg.items() if k != "password"}
    conn = None
    try:
        conn = with_retry(psycopg2.connect, **cfg)
        with conn.cursor() as cur:
            cur.execute("SELECT 1")
            row = cur.fetchone()
            if not row or row[0] != 1:
                raise RuntimeError("database ping failed")

        pg_ok = pgvector_working(conn)
        out = {
            "database": "connected",
            "pgvector": pg_ok,
            "config": safe_config,
        }
        if not pg_ok:
            out["pgvector_hint"] = (
                "Install pgvector on this PostgreSQL server, then run "
                "CREATE EXTENSION IF NOT EXISTS vector; on forensic_data."
            )
        return out
    except Exception as e:
        log.debug("Health check failed: %s", e)
        return {
            "database": "disconnected",
            "pgvector": False,
            "detail": str(e),
            "config": safe_config,
        }
    finally:
        if conn is not None:
            conn.close()


def ensure_pipeline_runs(conn):
    from database_setup import ensure_pipeline_runs as _ensure_pipeline_runs

    _ensure_pipeline_runs(conn)


def pipeline_runs_summary(limit=20):
    try:
        conn = get_connection()
        try:
            ensure_pipeline_runs(conn)
            with db_cursor(conn) as cur:
                cur.execute(
                    """
                    SELECT stage,
                           COUNT(*) AS runs,
                           COUNT(*) FILTER (WHERE status = 'success') AS succeeded,
                           COUNT(*) FILTER (WHERE status <> 'success') AS failed,
                           ROUND(AVG(duration_sec)::numeric, 3) AS avg_duration_sec,
                           MAX(started_at) AS last_run
                    FROM pipeline_runs
                    GROUP BY stage
                    ORDER BY last_run DESC NULLS LAST
                    """
                )
                stage_rows = cur.fetchall()
                by_stage = []
                for r in stage_rows:
                    by_stage.append(dict(r))

                cur.execute(
                    """
                    SELECT run_id, stage, status, duration_sec, started_at, metrics
                    FROM pipeline_runs ORDER BY run_id DESC LIMIT %s
                    """,
                    (limit,),
                )
                recent_rows = cur.fetchall()
                recent = []
                for r in recent_rows:
                    recent.append(dict(r))

            return {"by_stage": by_stage, "recent": recent}
        finally:
            conn.close()
    except Exception as e:
        return {"error": str(e), "by_stage": [], "recent": []}


__all__ = [
    "ROOT",
    "SCHEMA_DIR",
    "CORE_TABLES",
    "close_pool",
    "connection_pool",
    "db_cursor",
    "db_session",
    "db_transaction",
    "ensure_pipeline_runs",
    "get_connection",
    "get_db_config",
    "get_engine",
    "health_check",
    "init_schema",
    "pipeline_runs_summary",
    "pooled_connection",
    "project_root",
    "run_sql_file",
    "table_counts",
    "with_retry",
]
