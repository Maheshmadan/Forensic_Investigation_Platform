"""
Load CSV pipeline outputs into PostgreSQL (upsert - keeps existing rows).

Usage:
  python -m nlp.load_to_db --init
  python -m nlp.load_to_db --all
  python -m nlp.load_to_db --entities-only
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from pathlib import Path

import pandas as pd
import psycopg2.extras

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from database import get_connection, init_schema, project_root  # noqa: E402
from schema.message_table import INSERT_SQL, ensure_message_table, row_from_record  # noqa: E402

log = logging.getLogger(__name__)

ENTITY_DATA_DIR = None  # set by entity load tooling or env


def entity_data_dir() -> Path:
    if ENTITY_DATA_DIR:
        return Path(ENTITY_DATA_DIR)
    env = os.getenv("ENTITY_DATA_DIR", "")
    if env:
        return Path(env)
    data = project_root() / "data"
    if data.exists() and (data / "cases.csv").exists():
        return data
    return project_root() / "entity_and_event_extraction"


ENTITY_DIR = entity_data_dir()
ATTACHMENT_INDEX = (
    project_root()
    / "attachment_data"
    / "attachments"
    / "final_attachment_index.csv"
)


def _safe_str(val):
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    s = str(val).strip()
    return s if s and s.lower() not in ("nan", "none", "na") else None


def _parse_ts(val):
    if not _safe_str(val):
        return None
    try:
        return pd.to_datetime(val, utc=True)
    except Exception:
        return None


def _event_case_map(events_path: Path, case_events_path: Path | None, evidence_path: Path | None) -> dict[str, str]:
    case_map: dict[str, str] = {}
    if case_events_path and case_events_path.exists():
        ce = pd.read_csv(case_events_path, usecols=["event_id", "case_id"], low_memory=False)
        for _, r in ce.iterrows():
            eid, cid = _safe_str(r.get("event_id")), _safe_str(r.get("case_id"))
            if eid and cid:
                case_map[eid] = cid
    if evidence_path and evidence_path.exists():
        ev = pd.read_csv(evidence_path, usecols=["event_id", "case_id"], low_memory=False)
        for _, r in ev.iterrows():
            eid, cid = _safe_str(r.get("event_id")), _safe_str(r.get("case_id"))
            if eid and cid and eid not in case_map:
                case_map[eid] = cid
    return case_map


def link_events_to_cases(conn) -> int:
    """Set events.case_id from evidence_links where missing."""
    sql = """
        UPDATE events e
        SET case_id = sub.case_id
        FROM (
            SELECT DISTINCT ON (event_id) event_id, case_id
            FROM evidence_links
            WHERE event_id IS NOT NULL AND case_id IS NOT NULL
            ORDER BY event_id, evidence_id
        ) sub
        WHERE e.event_id = sub.event_id
          AND (e.case_id IS NULL OR e.case_id = '')
    """
    with conn.cursor() as cur:
        cur.execute(sql)
        n = cur.rowcount
    conn.commit()
    log.info("Linked case_id on %d events via evidence_links", n)
    return n


def _parse_msg_int(msg_id: str) -> int | None:
    if not msg_id:
        return None
    m = re.search(r"(\d+)$", str(msg_id).strip())
    return int(m.group(1)) if m else None


def sync_evidence_messages_from_postgres(conn) -> int:
    """
    Populate message_table for evidence citations from PostgreSQL messages/participants.
    No CSV reads — uses evidence_links + messages tables only.
    """
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT DISTINCT source_id FROM evidence_links
            WHERE source_table = 'message_table'
              AND source_id IS NOT NULL AND source_id <> ''
            """
        )
        msg_keys = [_safe_str(r[0]) for r in cur.fetchall() if _safe_str(r[0])]

    if not msg_keys:
        return 0

    int_ids = []
    text_ids = []
    for k in msg_keys:
        n = _parse_msg_int(k)
        if n is not None:
            int_ids.append(n)
        text_ids.append(k)

    sql = """
        SELECT
            m.message_id,
            m.source_message_id,
            m.date_utc,
            m.effective_body,
            m.clean_body,
            m.subject,
            m.thread_id,
            COALESCE(sp.display_name, sp.email_address) AS sender_name,
            COALESCE(sp.email_address, sp.normalized_email) AS sender_email,
            COALESCE(rn.names, '') AS receiver_names
        FROM messages m
        LEFT JOIN participants sp ON m.sender_id = sp.participant_id
        LEFT JOIN LATERAL (
            SELECT string_agg(DISTINCT p.display_name, '; ') AS names
            FROM message_participants mp
            JOIN participants p ON mp.participant_id = p.participant_id
            WHERE mp.message_id = m.message_id AND mp.role = 'to'
        ) rn ON TRUE
        WHERE m.message_id = ANY(%s)
    """
    rows_out = []
    with conn.cursor() as cur:
        if int_ids:
            cur.execute(sql, (list(set(int_ids)),))
            for r in cur.fetchall():
                mid_int, src_id, dt, eff, clean, subj, tid, sender, semail, receivers = r
                csv_mid = f"MSG{int(mid_int)}"
                body = _safe_str(eff) or _safe_str(clean) or ""
                row = row_from_record(
                    {
                        "message_id": csv_mid,
                        "source_message_id": _safe_str(src_id) or csv_mid,
                        "from_email": _safe_str(semail) or _safe_str(sender),
                        "to_email": _safe_str(receivers),
                        "subject": _safe_str(subj),
                        "date_utc": dt,
                        "clean_body": body,
                        "thread_id": f"THR{int(tid)}" if tid else None,
                        "sender_name": _safe_str(sender),
                        "receiver_names": _safe_str(receivers),
                        "source": "email",
                    },
                    source="email",
                )
                if row is not None:
                    rows_out.append(row)

    if not rows_out:
        log.warning("No messages resolved from PostgreSQL for evidence citations")
        return 0

    with conn.cursor() as cur:
        psycopg2.extras.execute_batch(cur, INSERT_SQL, rows_out, page_size=200)
    conn.commit()
    log.info("Synced %d citation messages from PostgreSQL messages -> message_table", len(rows_out))
    return len(rows_out)


def sync_evidence_messages_to_message_table(conn, evidence_path: Path | None = None) -> int:
    """Deprecated alias — always uses PostgreSQL."""
    return sync_evidence_messages_from_postgres(conn)


def build_case_events_from_db(conn) -> int:
    """Populate case_events from events + evidence_links when CSV case_events is absent."""
    sql = """
        INSERT INTO case_events (case_id, event_id, sequence_position, event_timestamp, source_message_id, added_at)
        SELECT
            e.case_id,
            e.event_id,
            ROW_NUMBER() OVER (PARTITION BY e.case_id ORDER BY e.timestamp NULLS LAST)::int,
            e.timestamp,
            e.source_id,
            COALESCE(e.extracted_at, NOW())
        FROM events e
        WHERE e.case_id IS NOT NULL AND e.case_id <> ''
        ON CONFLICT (case_id, event_id) DO NOTHING
    """
    with conn.cursor() as cur:
        cur.execute(sql)
        n = cur.rowcount
    conn.commit()
    log.info("Upserted %d case_events rows from events table", n)
    return n


def load_entities(conn, path: Path | None = None, chunk_size: int = 10000, max_rows: int | None = None) -> int:
    path = path or entity_data_dir() / "entities.csv"
    if not path.exists():
        log.warning("No entities.csv at %s", path)
        return 0

    sql = """
        INSERT INTO entities (
            entity_id, entity_type, canonical_name, raw_value, normalized_value,
            aliases, source_id, thread_id, mention_count, confidence,
            char_start, char_end, participant_id, is_resolved, money_numeric, extracted_at
        ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        ON CONFLICT (entity_id) DO NOTHING
    """
    total = 0
    for chunk in pd.read_csv(path, chunksize=chunk_size, low_memory=False):
        rows = []
        for _, r in chunk.iterrows():
            eid = _safe_str(r.get("entity_id"))
            if not eid:
                continue
            rows.append((
                eid,
                _safe_str(r.get("entity_type")),
                _safe_str(r.get("normalized_value")) or _safe_str(r.get("raw_value")),
                _safe_str(r.get("raw_value")),
                _safe_str(r.get("normalized_value")),
                None,
                _safe_str(r.get("source_id")),
                _safe_str(r.get("thread_id")),
                1,
                float(r["confidence_score"]) if pd.notna(r.get("confidence_score")) else None,
                int(r["char_start"]) if pd.notna(r.get("char_start")) else None,
                int(r["char_end"]) if pd.notna(r.get("char_end")) else None,
                _safe_str(r.get("participant_id")),
                bool(r.get("is_resolved")) if pd.notna(r.get("is_resolved")) else False,
                float(r["money_numeric"]) if pd.notna(r.get("money_numeric")) else None,
                _parse_ts(r.get("extracted_at")),
            ))
        if rows:
            with conn.cursor() as cur:
                psycopg2.extras.execute_batch(cur, sql, rows, page_size=500)
            conn.commit()
            total += len(rows)
            log.info("entities batch loaded (total %d)", total)
        if max_rows and total >= max_rows:
            log.info("Stopped entities at max_rows=%d", max_rows)
            break

    log.info("Loaded %d entities", total)
    return total


def load_cases(conn, path: Path | None = None) -> int:
    path = path or entity_data_dir() / "cases.csv"
    if not path.exists():
        log.warning("No cases.csv")
        return 0

    df = pd.read_csv(path, low_memory=False)
    rows = []
    for _, r in df.iterrows():
        cid = _safe_str(r.get("case_id"))
        if not cid:
            continue
        desc = f"{_safe_str(r.get('case_category')) or ''}: {_safe_str(r.get('case_name')) or ''}".strip(": ")
        rows.append((
            cid,
            _safe_str(r.get("case_name")) or cid,
            _safe_str(r.get("case_category")),
            desc,
            _safe_str(r.get("case_status")) or "Active",
            _safe_str(r.get("allegation_keywords")),
            None,
            _parse_ts(r.get("incident_date")),
            _parse_ts(r.get("date_range_start")),
            _parse_ts(r.get("date_range_end")),
            _safe_str(r.get("priority")),
            _safe_str(r.get("created_by")) or "system",
            _parse_ts(r.get("created_at")),
            _parse_ts(r.get("updated_at")),
            None,
        ))

    sql = """
        INSERT INTO cases (
            case_id, case_name, case_category, description, status,
            allegation_keywords, key_persons, incident_date,
            date_range_start, date_range_end, priority, created_by,
            created_at, updated_at, event_progression
        ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        ON CONFLICT (case_id) DO NOTHING
    """
    with conn.cursor() as cur:
        psycopg2.extras.execute_batch(cur, sql, rows, page_size=100)
    conn.commit()
    log.info("Loaded %d cases", len(rows))
    return len(rows)


def load_events(
    conn,
    events_path: Path | None = None,
    case_events_path: Path | None = None,
    evidence_path: Path | None = None,
) -> int:
    events_path = events_path or entity_data_dir() / "events.csv"
    case_events_path = case_events_path or entity_data_dir() / "case_events.csv"
    evidence_path = evidence_path or entity_data_dir() / "evidence_links.csv"
    if not events_path.exists():
        return 0

    case_map = _event_case_map(events_path, case_events_path, evidence_path)

    total = 0
    sql = """
        INSERT INTO events (
            event_id, case_id, event_type, timestamp, timestamp_start, timestamp_end,
            summary, confidence, matched_keywords, involved_participants,
            involved_entity_ids, supporting_evidence_ids, source_table, source_id,
            related_entity_ids, extracted_at
        ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        ON CONFLICT (event_id) DO NOTHING
    """
    for chunk in pd.read_csv(events_path, chunksize=5000, low_memory=False):
        rows = []
        for _, r in chunk.iterrows():
            eid = _safe_str(r.get("event_id"))
            if not eid:
                continue
            rows.append((
                eid,
                case_map.get(eid),
                _safe_str(r.get("event_type")),
                _parse_ts(r.get("event_timestamp")),
                None,
                None,
                _safe_str(r.get("event_description")),
                float(r["confidence_score"]) if pd.notna(r.get("confidence_score")) else None,
                _safe_str(r.get("keyword_matched")),
                None,
                _safe_str(r.get("involved_entity_ids")),
                None,
                "message_table",
                _safe_str(r.get("source_message_id")),
                None,
                _parse_ts(r.get("extracted_at")),
            ))
        if rows:
            with conn.cursor() as cur:
                psycopg2.extras.execute_batch(cur, sql, rows, page_size=200)
            conn.commit()
            total += len(rows)
            log.info("events batch loaded (total %d)", total)
    log.info("Loaded %d events", total)
    return total


def load_evidence_links(conn, path: Path | None = None) -> int:
    path = path or entity_data_dir() / "evidence_links.csv"
    if not path.exists():
        return 0

    df = pd.read_csv(path, low_memory=False)
    rows = []
    for _, r in df.iterrows():
        eid = _safe_str(r.get("evidence_id"))
        if not eid:
            continue
        msg_id = _safe_str(r.get("message_id"))
        att_id = _safe_str(r.get("attachment_id"))
        if att_id:
            src_table, src_id = "attachment_table", att_id
        else:
            src_table, src_id = "message_table", msg_id

        rows.append((
            eid,
            _safe_str(r.get("case_id")),
            _safe_str(r.get("event_id")),
            src_table,
            src_id,
            _safe_str(r.get("relevance_reason")),
            None,
            _safe_str(r.get("entity_id")),
            _safe_str(r.get("thread_id")),
            att_id,
            _safe_str(r.get("relevance_reason")),
            _safe_str(r.get("added_by")) or "system",
            _parse_ts(r.get("added_at")),
        ))

    sql = """
        INSERT INTO evidence_links (
            evidence_id, case_id, event_id, source_table, source_id,
            snippet, relevance_score, entity_id, thread_id, attachment_id,
            relevance_reason, added_by, created_at
        ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        ON CONFLICT (evidence_id) DO NOTHING
    """
    with conn.cursor() as cur:
        psycopg2.extras.execute_batch(cur, sql, rows, page_size=200)
    conn.commit()
    log.info("Loaded %d evidence links", len(rows))
    return len(rows)


def load_analyst_notes(conn, path: Path | None = None) -> int:
    path = path or entity_data_dir() / "analyst_notes.csv"
    if not path.exists():
        return 0

    df = pd.read_csv(path, low_memory=False)
    rows = []
    for i, r in df.iterrows():
        nid = _safe_str(r.get("note_id")) or f"NOTE{i+1:04d}"
        rows.append((
            nid,
            _safe_str(r.get("case_id")),
            None,
            i + 1,
            _safe_str(r.get("note_type")),
            _safe_str(r.get("note_text")),
            _safe_str(r.get("event_id")),
            None,
            _safe_str(r.get("note_type")),
            _safe_str(r.get("created_by")) or "system",
            _parse_ts(r.get("created_at")),
            bool(r.get("is_privileged")) if pd.notna(r.get("is_privileged")) else False,
        ))

    sql = """
        INSERT INTO analyst_notes (
            note_id, case_id, analyst_id, chapter_num, chapter_label,
            note_text, linked_event_id, linked_evidence_id, note_type,
            created_by, created_at, is_privileged
        ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        ON CONFLICT (note_id) DO NOTHING
    """
    with conn.cursor() as cur:
        psycopg2.extras.execute_batch(cur, sql, rows, page_size=100)
    conn.commit()
    log.info("Loaded %d analyst notes", len(rows))
    return len(rows)


def load_message_table_csv(conn, path: Path | None = None, chunk_size: int = 2000) -> int:
    from schema.message_table import rows_from_dataframe

    path = path or project_root() / "message_table.csv"
    if not path.exists():
        log.warning("No message_table.csv - timeline will use messages table only")
        return 0

    ensure_message_table(conn)
    total = 0
    for chunk in pd.read_csv(path, chunksize=chunk_size, low_memory=False):
        src = "email"
        if "source" in chunk.columns and len(chunk):
            src = _safe_str(chunk["source"].iloc[0]) or "email"
        rows = rows_from_dataframe(chunk, source=src)
        if rows:
            with conn.cursor() as cur:
                psycopg2.extras.execute_batch(cur, INSERT_SQL, rows, page_size=500)
            conn.commit()
            total += len(rows)
            log.info("message_table batch: %d (total %d)", len(rows), total)
    return total


def load_attachment_table(conn, path: Path | None = None) -> int:
    from nlp.load_core_tables import load_attachment_table as _load_att

    return _load_att(conn, path=path or ATTACHMENT_INDEX)


def load_rag_tables(limit: int | None = None) -> dict[str, int]:
    """Load CSVs via the RAG query CSV loader."""
    sys.path.insert(0, str(project_root() / "rag"))
    from query import get_conn, load_all_data  # type: ignore

    conn = get_conn()
    try:
        load_all_data(conn, limit=limit)
    finally:
        conn.close()
    return {"rag_loaded": 1}


def load_all_entity_tables(conn, data_dir: Path | None = None) -> dict[str, int]:
    d = data_dir or entity_data_dir()
    counts = {
        "cases": load_cases(conn, d / "cases.csv"),
        "events": load_events(conn, d / "events.csv", d / "case_events.csv", d / "evidence_links.csv"),
        "evidence_links": load_evidence_links(conn, d / "evidence_links.csv"),
        "analyst_notes": load_analyst_notes(conn, d / "analyst_notes.csv"),
    }
    link_events_to_cases(conn)
    counts["entities"] = load_entities(conn, d / "entities.csv", max_rows=100000)
    counts["citation_messages"] = sync_evidence_messages_to_message_table(conn, d / "evidence_links.csv")
    return counts


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Load CSV outputs into PostgreSQL")
    parser.add_argument("--init", action="store_true", help="Create schema + views")
    parser.add_argument("--all", action="store_true", help="Load all entity + message tables")
    parser.add_argument("--entities-only", action="store_true")
    parser.add_argument("--rag", action="store_true", help="Also load RAG messages/embeddings table shell")
    parser.add_argument("--limit", type=int, default=None, help="Limit messages for RAG load")
    args = parser.parse_args()

    if not any([args.init, args.all, args.entities_only, args.rag]):
        parser.print_help()
        return 1

    conn = get_connection()
    try:
        if args.init or args.all:
            init_schema(conn)

        if args.all or args.entities_only:
            counts = load_all_entity_tables(conn)
            print(json.dumps(counts, indent=2))

        if args.rag or args.all:
            load_rag_tables(limit=args.limit)
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
