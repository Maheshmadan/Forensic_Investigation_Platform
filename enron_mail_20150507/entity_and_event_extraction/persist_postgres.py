"""
Load entity/event pipeline outputs into PostgreSQL (forensic_data).

Staging CSVs under data/ are used only during extraction load — downstream modules
must read from PostgreSQL through the database layer and timeline extraction API.
"""

import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

log = logging.getLogger(__name__)


def persist_entity_outputs(
    data_dir=None,
    skip_entities=False,
    full_entities=False,
    entity_max_rows=None,
):
    """Load all entity pipeline CSVs from data_dir into forensic_data."""
    from utils.database import get_connection, init_schema, table_counts
    from database_setup import ensure_entity_tables
    import nlp.load_to_db as ldb

    if data_dir is None:
        data_dir = ROOT / "data"
    else:
        data_dir = Path(data_dir)

    if not data_dir.exists():
        raise FileNotFoundError("Entity data folder not found: " + str(data_dir))

    ldb.ENTITY_DATA_DIR = data_dir
    conn = get_connection()
    counts = {}
    try:
        init_schema(conn)
        ensure_entity_tables(conn)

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
            if full_entities:
                chunk = 5000
                max_rows = None
            else:
                chunk = 50_000
            counts["entities"] = ldb.load_entities(
                conn,
                data_dir / "entities.csv",
                chunk_size=chunk,
                max_rows=max_rows,
            )

        counts["citation_messages"] = ldb.sync_evidence_messages_from_postgres(conn)
        counts["db_totals"] = table_counts(conn)
    finally:
        conn.close()

    return counts
