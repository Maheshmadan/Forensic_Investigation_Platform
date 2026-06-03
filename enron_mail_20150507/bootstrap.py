from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("bootstrap")


def step_schema() -> None:
    from database import get_connection, init_schema, table_counts

    conn = get_connection()
    try:
        init_schema(conn)
        log.info("Database schema ready")
        print(json.dumps(table_counts(conn), indent=2))
    finally:
        conn.close()


def step_load(*, skip_message_table: bool = False) -> None:
    from database import get_connection, init_schema, table_counts
    from nlp.load_to_db import load_all_entity_tables, load_message_table_csv

    conn = get_connection()
    try:
        init_schema(conn)
        counts = load_all_entity_tables(conn)
        if not skip_message_table:
            msg_csv = ROOT / "message_table.csv"
            if msg_csv.exists():
                log.info("Loading message_table.csv (this can take a while)...")
                counts["message_table"] = load_message_table_csv(conn)
            else:
                log.warning("message_table.csv not found; skipping message load")
        print(json.dumps(counts, indent=2))
        print("DB counts:", json.dumps(table_counts(conn), indent=2))
    finally:
        conn.close()


def step_serve(host: str, port: int, *, reload: bool = False) -> None:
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
    log.info("Starting API at http://%s:%s/docs", host if host != "0.0.0.0" else "127.0.0.1", port)
    subprocess.check_call(cmd, cwd=str(ROOT))


def main() -> int:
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

    run_all = not any((args.schema, args.load, args.serve))

    if run_all or args.schema:
        step_schema()
    if run_all or args.load:
        step_load(skip_message_table=args.skip_message_table)
    if run_all or args.serve:
        step_serve(args.host, args.port, reload=args.reload)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
