import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
root_str = str(ROOT)
if root_str not in sys.path:
    sys.path.insert(0, root_str)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("bootstrap")


def step_schema():
    from utils.database import get_connection, table_counts
    from database_setup import ensure_database_exists, ensure_schema

    ensure_database_exists()
    ensure_schema()
    conn = get_connection()
    try:
        log.info("Database schema ready")
        counts = table_counts(conn)
        print(json.dumps(counts, indent=2))
    finally:
        conn.close()


def step_load(skip_message_table=False):
    from utils.database import get_connection, init_schema, table_counts
    from database_setup import ensure_database_exists
    from nlp.load_to_db import load_all_entity_tables, load_message_table_csv

    ensure_database_exists()
    conn = get_connection()
    try:
        init_schema(conn)
        counts = load_all_entity_tables(conn)
        if not skip_message_table:
            msg_csv = ROOT / "message_table.csv"
            if msg_csv.exists():
                log.info("Loading message_table.csv (this can take a while)...")
                msg_count = load_message_table_csv(conn)
                counts["message_table"] = msg_count
            else:
                log.warning("message_table.csv not found; skipping message load")
        print(json.dumps(counts, indent=2))
        db_counts = table_counts(conn)
        print("DB counts:", json.dumps(db_counts, indent=2))
    finally:
        conn.close()


def step_serve(host, port, reload=False):
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "server:app",
        "--host",
        host,
        "--port",
        str(port),
    ]
    if reload:
        cmd.append("--reload")
    display_host = host
    if host == "0.0.0.0":
        display_host = "127.0.0.1"
    log.info("Starting API at http://%s:%s/docs", display_host, port)
    subprocess.check_call(cmd, cwd=str(ROOT))


def step_mlflow_check():
    """Verify MLflow connectivity and log bootstrap run."""
    from observability.tracker import get_tracker

    tracker = get_tracker()
    if tracker.is_enabled():
        log.info("MLflow tracking is enabled")
        with tracker.start_run("bootstrap", run_type="setup"):
            tracker._set_tags({"bootstrap": "true"})
    else:
        log.info(
            "MLflow tracking is disabled (set MLFLOW_DISABLED=0 and MLFLOW_TRACKING_URI to enable)"
        )


def main():
    parser = argparse.ArgumentParser(
        description="E-Discovery platform: one script for schema, CSV load, and API"
    )
    parser.add_argument("--schema", action="store_true", help="Create/update PostgreSQL schema")
    parser.add_argument("--load", action="store_true", help="Load bundled entity/case CSVs into DB")
    parser.add_argument(
        "--skip-message-table",
        action="store_true",
        help="Skip large message_table.csv load (faster; search uses what is already in DB)",
    )
    parser.add_argument("--serve", action="store_true", help="Start FastAPI (server:app)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true", help="Uvicorn auto-reload (dev)")
    args = parser.parse_args()

    run_schema = args.schema
    run_load = args.load
    run_serve = args.serve
    run_all = not any((run_schema, run_load, run_serve))

    step_mlflow_check()

    if run_all or run_schema:
        step_schema()
    if run_all or run_load:
        step_load(skip_message_table=args.skip_message_table)
    if run_all or run_serve:
        step_serve(args.host, args.port, reload=args.reload)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
