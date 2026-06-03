from __future__ import annotations

import logging
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, TypeVar

import psycopg2
import psycopg2.extras
from psycopg2 import OperationalError
from psycopg2.pool import ThreadedConnectionPool
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
load_dotenv()

SCHEMA_DIR = ROOT / "schema"

T = TypeVar("T")


def project_root() -> Path:
    return Path(os.getenv("PROJECT_ROOT", str(ROOT)))


def get_db_config() -> dict[str, str]:
    return {
        "host": os.getenv("DB_HOST", "127.0.0.1"),
        "port": os.getenv("DB_PORT", "5432"),
        "dbname": os.getenv("DB_NAME", "forensic_data"),
        "user": os.getenv("DB_USER", "postgres"),
        "password": os.getenv("DB_PASSWORD", ""),
    }


def _retry_cfg() -> tuple[int, float]:
    retries = int(os.getenv("DB_CONNECT_RETRIES", "3"))
    backoff = float(os.getenv("DB_CONNECT_BACKOFF_SEC", "1.0"))
    return max(1, retries), max(0.0, backoff)


def with_retry(fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    retries, backoff = _retry_cfg()
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            return fn(*args, **kwargs)
        except OperationalError as exc:
            last_exc = exc
            if attempt == retries:
                break
            wait = backoff * (2 ** (attempt - 1))
            log.warning("DB op failed (attempt %d/%d): %s; retrying in %.1fs",
                        attempt, retries, exc, wait)
            time.sleep(wait)
    assert last_exc is not None
    raise last_exc


def get_connection():
    cfg = get_db_config()
    return with_retry(psycopg2.connect, **cfg)


_POOL: ThreadedConnectionPool | None = None


def connection_pool() -> ThreadedConnectionPool:
    global _POOL
    if _POOL is None:
        cfg = get_db_config()
        pmin = int(os.getenv("DB_POOL_MIN", "1"))
        pmax = int(os.getenv("DB_POOL_MAX", "10"))

        def _build() -> ThreadedConnectionPool:
            return ThreadedConnectionPool(pmin, pmax, **cfg)

        _POOL = with_retry(_build)
        log.info("Initialized DB connection pool (min=%d, max=%d)", pmin, pmax)
    return _POOL


def close_pool() -> None:
    global _POOL
    if _POOL is not None:
        _POOL.closeall()
        _POOL = None


@contextmanager
def pooled_connection() -> Iterator[Any]:
    pool = connection_pool()
    conn = pool.getconn()
    try:
        yield conn
    finally:
        pool.putconn(conn)


@contextmanager
def db_transaction() -> Iterator[Any]:
    with pooled_connection() as conn:
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise


@contextmanager
def db_session(dict_rows: bool = True) -> Iterator[Any]:
    with db_transaction() as conn:
        factory = psycopg2.extras.RealDictCursor if dict_rows else None
        cur = conn.cursor(cursor_factory=factory)
        try:
            yield cur
        finally:
            cur.close()


_ENGINE: Engine | None = None


def get_engine(*, fresh: bool = False) -> Engine:
    global _ENGINE
    if _ENGINE is not None and not fresh:
        return _ENGINE
    cfg = get_db_config()
    url = (
        f"postgresql+psycopg2://{cfg['user']}:{cfg['password']}"
        f"@{cfg['host']}:{cfg['port']}/{cfg['dbname']}"
    )
    pmax = int(os.getenv("DB_POOL_MAX", "10"))

    def _build() -> Engine:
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
def db_cursor(conn, dict_rows: bool = True) -> Iterator[Any]:
    factory = psycopg2.extras.RealDictCursor if dict_rows else None
    cur = conn.cursor(cursor_factory=factory)
    try:
        yield cur
    finally:
        cur.close()


def run_sql_file(conn, path: Path, *, ignore_errors: bool = False) -> None:
    sql = path.read_text(encoding="utf-8", errors="replace")
    statements = [s.strip() for s in sql.split(";") if s.strip() and not s.strip().startswith("--")]
    with conn.cursor() as cur:
        for stmt in statements:
            try:
                cur.execute(stmt)
            except Exception as e:
                conn.rollback()
                if ignore_errors:
                    log.warning("Skipped SQL statement (%s): %s...", type(e).__name__, stmt[:60])
                else:
                    raise
        conn.commit()
    log.info("Ran SQL file: %s (%d statements)", path.name, len(statements))


def init_schema(conn=None, *, include_views: bool = True) -> None:
    own_conn = conn is None
    if own_conn:
        conn = get_connection()
    try:
        with conn.cursor() as cur:
            try:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                conn.commit()
            except Exception as e:
                conn.rollback()
                log.warning("pgvector extension not available (RAG search needs it): %s", e)

        ddl = SCHEMA_DIR / "ddl.sql"
        if ddl.exists():
            sql = ddl.read_text(encoding="utf-8", errors="replace")
            sql = sql.replace("CREATE EXTENSION IF NOT EXISTS vector;", "-- vector skipped")
            with conn.cursor() as cur:
                statements = [s.strip() for s in sql.split(";") if s.strip() and not s.strip().startswith("--")]
                for stmt in statements:
                    try:
                        cur.execute(stmt)
                        conn.commit()
                    except Exception as e:
                        conn.rollback()
                        log.warning("DDL skip: %s | %s...", type(e).__name__, stmt[:50])
            log.info("DDL applied (non-fatal skips logged)")

        if include_views:
            views = SCHEMA_DIR / "views.sql"
            if views.exists():
                run_sql_file(conn, views, ignore_errors=True)

        from schema.message_table import ensure_message_table

        ensure_message_table(conn)
    finally:
        if own_conn:
            conn.close()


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


def table_counts(conn=None, tables: list[str] | None = None) -> dict[str, int]:
    own_conn = conn is None
    if own_conn:
        conn = get_connection()
    counts: dict[str, int] = {}
    tables = tables or CORE_TABLES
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
                if not cur.fetchone()["exists"]:
                    counts[t] = 0
                    continue
                cur.execute(f"SELECT COUNT(*) AS n FROM {t}")
                counts[t] = int(cur.fetchone()["n"])
    finally:
        if own_conn:
            conn.close()
    return counts


def pgvector_enabled(conn) -> bool:
    """True if the pgvector extension is installed in this database."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT EXISTS(SELECT 1 FROM pg_extension WHERE extname = 'vector');"
        )
        row = cur.fetchone()
    return bool(row[0] if row else False)


def ensure_pgvector(conn=None) -> bool:
    """Create pgvector extension if the server supports it."""
    own = conn is None
    if own:
        conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        conn.commit()
        ok = pgvector_enabled(conn)
        if ok:
            log.info("pgvector extension ready")
        return ok
    except Exception as e:
        conn.rollback()
        log.warning("pgvector extension not available (RAG vector search needs it): %s", e)
        return False
    finally:
        if own:
            conn.close()


def health_check() -> dict[str, Any]:
    try:
        conn = get_connection()
        try:
            out: dict[str, Any] = {
                "database": "connected",
                "pgvector": pgvector_enabled(conn),
                "config": {k: v for k, v in get_db_config().items() if k != "password"},
            }
            if not out["pgvector"]:
                out["pgvector_hint"] = (
                    "Run CREATE EXTENSION vector; on forensic_data, or use Docker Postgres (pgvector/pgvector)."
                )
            return out
        finally:
            conn.close()
    except Exception as e:
        return {"database": "error", "detail": str(e)}


def ensure_pipeline_runs(conn) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS pipeline_runs (
                run_id       SERIAL PRIMARY KEY,
                stage        TEXT NOT NULL,
                status       TEXT NOT NULL DEFAULT 'success',
                params       JSONB,
                metrics      JSONB,
                duration_sec DOUBLE PRECISION,
                started_at   TIMESTAMP DEFAULT NOW()
            );
            """
        )
        cur.execute("CREATE INDEX IF NOT EXISTS idx_pipeline_runs_stage ON pipeline_runs(stage);")
    conn.commit()


def record_pipeline_run(
    stage: str,
    status: str = "success",
    params: dict | None = None,
    metrics: dict | None = None,
    duration_sec: float | None = None,
) -> None:
    import json

    try:
        conn = get_connection()
        try:
            ensure_pipeline_runs(conn)
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO pipeline_runs (stage, status, params, metrics, duration_sec)
                    VALUES (%s, %s, %s::jsonb, %s::jsonb, %s)
                    """,
                    (
                        stage,
                        status,
                        json.dumps(params or {}, default=str),
                        json.dumps({k: v for k, v in (metrics or {}).items()
                                    if isinstance(v, (int, float)) and not isinstance(v, bool)}),
                        duration_sec,
                    ),
                )
            conn.commit()
        finally:
            conn.close()
    except Exception as e:  # pragma: no cover - telemetry must never break flow
        log.debug("record_pipeline_run skipped: %s", e)


def pipeline_runs_summary(limit: int = 20) -> dict[str, Any]:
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
                by_stage = [dict(r) for r in cur.fetchall()]
                cur.execute(
                    """
                    SELECT run_id, stage, status, duration_sec, started_at, metrics
                    FROM pipeline_runs ORDER BY run_id DESC LIMIT %s
                    """,
                    (limit,),
                )
                recent = [dict(r) for r in cur.fetchall()]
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
    "record_pipeline_run",
    "run_sql_file",
    "table_counts",
    "with_retry",
]
