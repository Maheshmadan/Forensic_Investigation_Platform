"""
Load core CSV tables (participants, threads, messages via RAG loader, attachments)
and link attachments to messages by normalized email_id / source_message_id.
"""

from __future__ import annotations

import logging
import re
import sys
from pathlib import Path

import pandas as pd
import psycopg2.extras

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from database import get_connection, init_schema, project_root  # noqa: E402
from nlp.schema_migrations import ensure_core_migrations  # noqa: E402

log = logging.getLogger(__name__)

ATTACHMENT_INDEX = (
    project_root()
    / "attachment_data"
    / "attachments"
    / "final_attachment_index.csv"
)
PDF_DIR = project_root() / "attachment_data" / "attachments" / "attachments"


def normalize_source_message_id(val) -> str | None:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    s = str(val).strip().strip("<>").strip()
    return s if s else None


def parse_int_id(val):
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    s = str(val).strip()
    m = re.search(r"(\d+)$", s)
    return int(m.group(1)) if m else None


def _safe_str(val):
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    s = str(val).strip()
    return s if s and s.lower() not in ("nan", "none", "na") else None


def _parse_confidence(val):
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip().lower()
    if s in ("high", "h"):
        return 0.9
    if s in ("medium", "med", "m"):
        return 0.6
    if s in ("low", "l"):
        return 0.3
    try:
        return float(s)
    except ValueError:
        return None


def _parse_ts(val):
    if not _safe_str(val):
        return None
    try:
        return pd.to_datetime(val, utc=True)
    except Exception:
        return None


def resolve_pdf_path(r: pd.Series) -> str | None:
    """Prefer pdf_filename under attachment_data/attachments/attachments/."""
    name = _safe_str(r.get("pdf_filename"))
    if not name:
        att_name = _safe_str(r.get("attachment_name"))
        if att_name and att_name.upper().startswith("ATT-"):
            name = att_name
    if not name:
        return None
    direct = PDF_DIR / name
    if direct.is_file():
        return str(direct.resolve())
    hint = _safe_str(r.get("attachment_path"))
    if hint and Path(hint).is_file():
        return str(Path(hint).resolve())
    return str(direct) if direct.suffix else None


def load_attachment_table(conn, path: Path | None = None) -> int:
    path = path or ATTACHMENT_INDEX
    if not path.exists():
        log.warning("No attachment index at %s", path)
        return 0

    ensure_core_migrations(conn)
    df = pd.read_csv(path, low_memory=False)
    rows = []
    for _, r in df.iterrows():
        aid = _safe_str(r.get("attachment_id"))
        if not aid:
            continue
        email_raw = _safe_str(r.get("email_id"))
        src_id = normalize_source_message_id(email_raw)
        pdf_fn = _safe_str(r.get("pdf_filename"))
        pdf_path = resolve_pdf_path(r)
        rows.append((
            aid,
            email_raw,
            src_id,
            _safe_str(r.get("attachment_name") or pdf_fn),
            pdf_fn,
            pdf_path,
            _safe_str(r.get("attachment_label")),
            _safe_str(r.get("attachment_hint")),
            _safe_str(r.get("sender")),
            _safe_str(r.get("receiver")),
            _parse_ts(r.get("timestamp") or r.get("date")),
            _safe_str(r.get("subject") or r.get("email_subject")),
            _safe_str(r.get("short_attachment_description")),
        ))

    sql = """
        INSERT INTO attachment_table (
            attachment_id, email_id, source_message_id,
            attachment_name, pdf_filename, pdf_path,
            attachment_label, attachment_hint,
            sender, receiver, date, subject,
            short_attachment_description
        ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        ON CONFLICT (attachment_id) DO NOTHING
    """
    with conn.cursor() as cur:
        psycopg2.extras.execute_batch(cur, sql, rows, page_size=200)
    conn.commit()
    log.info("Loaded %d attachment rows (upsert)", len(rows))
    return len(rows)


def link_attachments_to_messages(conn) -> dict[str, int]:
    ensure_core_migrations(conn)
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE attachment_table a
            SET message_id_int = m.message_id
            FROM messages m
            WHERE a.message_id_int IS NULL
              AND TRIM(BOTH '<>' FROM COALESCE(m.source_message_id, '')) = TRIM(
                  BOTH '<>' FROM COALESCE(a.source_message_id, a.email_id, '')
              )
              AND TRIM(BOTH '<>' FROM COALESCE(m.source_message_id, '')) <> ''
            """
        )
        linked_att = cur.rowcount

        cur.execute(
            """
            UPDATE messages m
            SET attachment_id = sub.attachment_id
            FROM (
                SELECT DISTINCT ON (message_id_int)
                    message_id_int, attachment_id
                FROM attachment_table
                WHERE message_id_int IS NOT NULL
                ORDER BY message_id_int, attachment_id
            ) sub
            WHERE m.message_id = sub.message_id_int
              AND (m.attachment_id IS NULL OR m.attachment_id = '')
            """
        )
        linked_msg = cur.rowcount
    conn.commit()

    with conn.cursor() as cur:
        cur.execute(
            "SELECT COUNT(*) FROM attachment_table WHERE message_id_int IS NOT NULL"
        )
        with_link = cur.fetchone()[0]
        cur.execute("SELECT COUNT(*) FROM attachment_table")
        total = cur.fetchone()[0]

    stats = {
        "attachments_linked": linked_att,
        "messages_attachment_id_set": linked_msg,
        "attachments_with_message_id": with_link,
        "attachments_total": total,
    }
    log.info("Attachment link stats: %s", stats)
    return stats


def load_rag_from_csv(limit: int | None = None) -> None:
    sys.path.insert(0, str(ROOT / "rag"))
    from query import get_conn, load_all_data  # type: ignore

    conn = get_conn()
    try:
        load_all_data(conn, limit=limit)
    finally:
        conn.close()


def load_core_all(
    conn,
    *,
    rag_limit: int | None = None,
    skip_rag: bool = False,
    skip_attachments: bool = False,
) -> dict:
    init_schema(conn)
    ensure_core_migrations(conn)
    out: dict = {}
    if not skip_rag:
        load_rag_from_csv(limit=rag_limit)
        out["rag"] = "loaded"
    if not skip_attachments:
        out["attachments"] = load_attachment_table(conn)
        out["attachment_link"] = link_attachments_to_messages(conn)
    return out


def main() -> int:
    import argparse
    import json

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Load core tables + link attachments")
    parser.add_argument("--init", action="store_true")
    parser.add_argument("--rag", action="store_true", help="Load participants/threads/messages from CSVs")
    parser.add_argument("--attachments", action="store_true")
    parser.add_argument("--link-only", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    conn = get_connection()
    try:
        if args.init:
            init_schema(conn)
            ensure_core_migrations(conn)
        if args.link_only:
            print(json.dumps(link_attachments_to_messages(conn), indent=2))
            return 0
        if args.rag or args.attachments:
            counts = load_core_all(
                conn,
                rag_limit=args.limit,
                skip_rag=not args.rag,
                skip_attachments=not args.attachments,
            )
            print(json.dumps(counts, indent=2))
            return 0
        parser.print_help()
        return 1
    finally:
        conn.close()


if __name__ == "__main__":
    sys.exit(main())
