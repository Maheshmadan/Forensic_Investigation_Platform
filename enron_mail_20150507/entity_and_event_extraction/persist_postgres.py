"""
Load entity/event pipeline outputs into PostgreSQL (forensic_data).

Staging CSVs under data/ are used only during extraction load — downstream modules
must read from PostgreSQL through the database layer and timeline extraction API.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

log = logging.getLogger(__name__)


def persist_entity_outputs(
    data_dir: Path | None = None,
    *,
    skip_entities: bool = False,
    full_entities: bool = False,
    entity_max_rows: int | None = None,
) -> dict[str, int]:
    """Load all entity pipeline CSVs from data_dir into forensic_data."""
    from database import get_connection, init_schema, table_counts
    import nlp.load_to_db as ldb
    import tools.setup_entity_tables as setup

    data_dir = Path(data_dir or ROOT / "data")
    if not data_dir.exists():
        raise FileNotFoundError(f"Entity data folder not found: {data_dir}")

    ldb.ENTITY_DATA_DIR = data_dir
    conn = get_connection()
    counts: dict[str, int] = {}
    try:
        init_schema(conn)
        with conn.cursor() as cur:
            for stmt in setup.SQL.split(";"):
                s = stmt.strip()
                if s:
                    cur.execute(s)
        conn.commit()

        counts["cases"] = ldb.load_cases(conn, data_dir / "cases.csv")
        counts["events"] = ldb.load_events(
            conn,
            data_dir / "events.csv",
            data_dir / "case_events.csv",
            data_dir / "evidence_links.csv",
        )
        counts["evidence_links"] = ldb.load_evidence_links(conn, data_dir / "evidence_links.csv")
        counts["analyst_notes"] = ldb.load_analyst_notes(conn, data_dir / "analyst_notes.csv")
        counts["events_linked"] = ldb.link_events_to_cases(conn)
        counts["case_events"] = ldb.build_case_events_from_db(conn)

        if skip_entities:
            log.info("Skipping entities load")
        else:
            max_rows = entity_max_rows
            if max_rows is None and not full_entities:
                max_rows = 500_000
            chunk = 5000 if full_entities else 50_000
            counts["entities"] = ldb.load_entities(
                conn,
                data_dir / "entities.csv",
                chunk_size=chunk,
                max_rows=None if full_entities else max_rows,
            )

        counts["citation_messages"] = ldb.sync_evidence_messages_from_postgres(conn)
        counts["db_totals"] = table_counts(conn)
    finally:
        conn.close()

    return counts
