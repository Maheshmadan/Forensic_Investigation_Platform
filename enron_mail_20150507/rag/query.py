# Database setup, CSV load, embeddings storage, validation tests
#
# Usage:
#   python query.py --phase1          # data quality checks
#   python query.py --load            # load CSVs into PostgreSQL
# Append-only: no DROP/TRUNCATE/DELETE; loads use ON CONFLICT DO NOTHING.
#   python query.py --phase2          # retrieval quality tests (needs embeddings)

import argparse
import os
import re
import sys
from pathlib import Path

import pandas as pd
import psycopg2
import psycopg2.extras
from dotenv import load_dotenv

load_dotenv()

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from utils.database import get_connection, get_db_config, project_root  # noqa: E402

PROJECT_ROOT = project_root()
EFFECTIVE_BODY_CSV = PROJECT_ROOT / "effective_body.csv"
THREADS_CSV = PROJECT_ROOT / "threads.csv"
PARTICIPANTS_CSV = PROJECT_ROOT / "participants.csv"
MESSAGE_PARTICIPANTS_CSV = PROJECT_ROOT / "message_participants.csv"

DB_CONFIG = get_db_config()  # 127.0.0.1:5432 forensic_data

EMBEDDING_DIM = 384
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def get_conn():
    return get_connection()


def parse_int_id(val):
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    s = str(val).strip()
    m = re.search(r"(\d+)$", s)
    return int(m.group(1)) if m else None


def has_text(val):
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return False
    s = str(val).strip()
    return bool(s) and s not in ("NA", "nan", "None")


def pick_body(clean_body, effective_body):
    if clean_body and len(str(clean_body).strip()) > 30:
        return str(clean_body).strip()
    return str(effective_body or "").strip()


def setup_extensions(conn):
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    conn.commit()
    print("pgvector extension ready")


def setup_base_tables(conn):
    sql = """
    CREATE TABLE IF NOT EXISTS participants (
        participant_id   INTEGER PRIMARY KEY,
        display_name     TEXT,
        raw_name         TEXT,
        email_address    TEXT,
        normalized_email TEXT,
        organization     TEXT,
        first_seen_date  TIMESTAMP,
        last_seen_date   TIMESTAMP,
        message_count    INTEGER,
        ingested_at      TEXT
    );

    CREATE TABLE IF NOT EXISTS threads (
        thread_id          INTEGER PRIMARY KEY,
        source_thread_id   TEXT,
        subject            TEXT,
        start_date_utc     TIMESTAMP,
        end_date_utc       TIMESTAMP,
        message_count      INTEGER,
        participant_count  INTEGER,
        max_forward_depth  INTEGER,
        source             TEXT
    );

    CREATE TABLE IF NOT EXISTS messages (
        message_id          INTEGER PRIMARY KEY,
        source_message_id   TEXT,
        thread_id           INTEGER REFERENCES threads(thread_id),
        parent_message_id   INTEGER,
        forward_depth       INTEGER,
        date_utc            TIMESTAMP,
        sender_id           INTEGER REFERENCES participants(participant_id),
        clean_body          TEXT,
        effective_body      TEXT,
        body_source         TEXT,
        subject             TEXT,
        source              TEXT,
        attachment_id       TEXT
    );

    CREATE TABLE IF NOT EXISTS message_participants (
        message_id      INTEGER NOT NULL,
        participant_id  INTEGER NOT NULL,
        role            TEXT NOT NULL,
        PRIMARY KEY (message_id, participant_id, role)
    );

    CREATE INDEX IF NOT EXISTS idx_messages_thread ON messages(thread_id);
    CREATE INDEX IF NOT EXISTS idx_messages_date ON messages(date_utc);
    CREATE INDEX IF NOT EXISTS idx_mp_message ON message_participants(message_id);
    """
    with conn.cursor() as cur:
        cur.execute(sql)
    conn.commit()
    print("Base tables ready (participants, threads, messages, message_participants)")


_EMBEDDINGS_DDL = f"""
    CREATE TABLE IF NOT EXISTS embeddings (
        embedding_id         SERIAL PRIMARY KEY,
        thread_id            INTEGER NOT NULL REFERENCES threads(thread_id),
        chunk_index          INTEGER NOT NULL DEFAULT 1,
        message_ids_in_chunk INTEGER[] NOT NULL,
        chunk_text           TEXT NOT NULL,
        token_count          INTEGER,
        embedding            vector({EMBEDDING_DIM}),
        embedding_model      VARCHAR(100),
        created_at           TIMESTAMP DEFAULT NOW()
    );
"""


def ensure_embeddings_table(conn):
    with conn.cursor() as cur:
        cur.execute(_EMBEDDINGS_DDL)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_embeddings_thread ON embeddings(thread_id);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_embeddings_model ON embeddings(embedding_model);")
    conn.commit()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS uq_embeddings_thread_chunk "
                "ON embeddings(thread_id, chunk_index);"
            )
        conn.commit()
    except Exception as e:
        conn.rollback()
        print(f"Note: skipped unique index on embeddings (legacy duplicates?): {e}")
    print("Embeddings table ready (incremental; existing rows preserved)")


def embedded_thread_ids(conn) -> set:
    with conn.cursor() as cur:
        cur.execute("SELECT DISTINCT thread_id FROM embeddings;")
        return {r[0] for r in cur.fetchall()}


def create_vector_index(conn):
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM embeddings WHERE embedding IS NOT NULL;")
        n = cur.fetchone()[0]
    if n < 100:
        print(f"Skipping vector index (only {n} rows)")
        return

    lists = min(100, max(10, n // 100))
    attempts = [
        ("ivfflat", f"CREATE INDEX idx_embeddings_vector ON embeddings "
                    f"USING ivfflat (embedding vector_cosine_ops) WITH (lists = {lists});"),
        ("hnsw", "CREATE INDEX idx_embeddings_vector ON embeddings "
                 "USING hnsw (embedding vector_cosine_ops);"),
    ]
    for method, create_sql in attempts:
        safe_sql = create_sql.replace(
            "CREATE INDEX idx_embeddings_vector",
            "CREATE INDEX IF NOT EXISTS idx_embeddings_vector",
            1,
        )
        try:
            with conn.cursor() as cur:
                cur.execute(safe_sql)
            conn.commit()
            print(f"Vector similarity index ready ({method})")
            return
        except Exception as e:
            conn.rollback()
            print(f"{method} index unavailable: {e}")
    print("No vector index created (pgvector index methods unavailable); "
          "queries will use a sequential scan.")


def build_sender_map():
    mp = pd.read_csv(MESSAGE_PARTICIPANTS_CSV, usecols=["message_id", "participant_id", "role"])
    mp = mp[mp["role"].astype(str).str.lower() == "from"]
    mp["message_id"] = mp["message_id"].map(parse_int_id)
    mp["participant_id"] = mp["participant_id"].map(parse_int_id)
    mp = mp.dropna(subset=["message_id", "participant_id"])
    return dict(zip(mp["message_id"].astype(int), mp["participant_id"].astype(int)))


def load_participants(conn, path=PARTICIPANTS_CSV):
    df = pd.read_csv(path, low_memory=False)
    rows = []
    for _, r in df.iterrows():
        pid = parse_int_id(r.get("participant_id"))
        if pid is None:
            continue
        rows.append((
            pid, r.get("display_name"), r.get("raw_name"), r.get("email_address"),
            r.get("normalized_email"), r.get("organization"),
            pd.to_datetime(r.get("first_seen_date"), errors="coerce"),
            pd.to_datetime(r.get("last_seen_date"), errors="coerce"),
            int(r["message_count"]) if has_text(r.get("message_count")) else None,
            str(r.get("ingested_at") or ""),
        ))
    with conn.cursor() as cur:
        psycopg2.extras.execute_batch(
            cur,
            """INSERT INTO participants (
                participant_id, display_name, raw_name, email_address,
                normalized_email, organization, first_seen_date, last_seen_date,
                message_count, ingested_at
            ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
            ON CONFLICT (participant_id) DO NOTHING""",
            rows,
            page_size=500,
        )
    conn.commit()
    print(f"Loaded {len(rows)} participants")


def load_threads(conn, path=THREADS_CSV):
    df = pd.read_csv(path, low_memory=False)
    rows = []
    for _, r in df.iterrows():
        tid = parse_int_id(r.get("thread_id"))
        if tid is None:
            continue
        subj = r.get("subject")
        if not has_text(subj):
            subj = None
        rows.append((
            tid,
            r.get("source_thread_id") if has_text(r.get("source_thread_id")) else None,
            subj,
            pd.to_datetime(r.get("start_date_utc"), errors="coerce", utc=True),
            pd.to_datetime(r.get("end_date_utc"), errors="coerce", utc=True),
            int(r["message_count"]) if has_text(r.get("message_count")) else 0,
            int(r["participant_count"]) if has_text(r.get("participant_count")) else 0,
            int(r["max_forward_depth"]) if has_text(r.get("max_forward_depth")) else 1,
            r.get("source"),
        ))
    with conn.cursor() as cur:
        psycopg2.extras.execute_batch(
            cur,
            """INSERT INTO threads (
                thread_id, source_thread_id, subject, start_date_utc, end_date_utc,
                message_count, participant_count, max_forward_depth, source
            ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
            ON CONFLICT (thread_id) DO NOTHING""",
            rows,
            page_size=500,
        )
    conn.commit()
    print(f"Loaded {len(rows)} threads")


def load_messages(conn, sender_map, limit=None):
    df = pd.read_csv(EFFECTIVE_BODY_CSV, low_memory=False, nrows=limit)
    rows = []
    skipped = 0
    for _, r in df.iterrows():
        mid = parse_int_id(r.get("message_id"))
        tid = parse_int_id(r.get("thread_id"))
        if mid is None or tid is None or not has_text(r.get("effective_body")):
            skipped += 1
            continue
        clean = r.get("clean_body")
        clean_s = str(clean).strip() if has_text(clean) else None
        subj = r.get("subject") if has_text(r.get("subject")) else None
        rows.append((
            mid,
            str(r.get("source_message_id") or ""),
            tid,
            parse_int_id(r.get("parent_message_id")),
            int(r["forward_depth"]) if has_text(r.get("forward_depth")) else None,
            pd.to_datetime(r.get("date_utc"), errors="coerce", utc=True),
            sender_map.get(mid),
            clean_s,
            str(r["effective_body"]).strip(),
            str(r.get("body_source") or ""),
            subj,
            r.get("source"),
        ))
    with conn.cursor() as cur:
        psycopg2.extras.execute_batch(
            cur,
            """INSERT INTO messages (
                message_id, source_message_id, thread_id, parent_message_id,
                forward_depth, date_utc, sender_id, clean_body, effective_body,
                body_source, subject, source
            ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
            ON CONFLICT (message_id) DO NOTHING""",
            rows,
            page_size=500,
        )
    conn.commit()
    print(f"Loaded {len(rows)} messages (skipped {skipped})")


def load_message_participants(conn, limit_message_ids=None):
    df = pd.read_csv(MESSAGE_PARTICIPANTS_CSV, low_memory=False)
    rows = []
    for _, r in df.iterrows():
        mid = parse_int_id(r.get("message_id"))
        pid = parse_int_id(r.get("participant_id"))
        role = str(r.get("role") or "").strip().lower()
        if mid is None or pid is None or not role:
            continue
        if limit_message_ids is not None and mid not in limit_message_ids:
            continue
        rows.append((mid, pid, role))

    with conn.cursor() as cur:
        psycopg2.extras.execute_batch(
            cur,
            """INSERT INTO message_participants (message_id, participant_id, role)
               VALUES (%s,%s,%s)
               ON CONFLICT DO NOTHING""",
            rows,
            page_size=1000,
        )
    conn.commit()
    print(f"Loaded {len(rows)} message_participants rows")


def load_all_data(conn, limit=None):
    setup_extensions(conn)
    setup_base_tables(conn)
    sender_map = build_sender_map()
    load_participants(conn)
    load_threads(conn)
    load_messages(conn, sender_map, limit=limit)
    if limit:
        with conn.cursor() as cur:
            cur.execute("SELECT message_id FROM messages;")
            mids = {r[0] for r in cur.fetchall()}
        load_message_participants(conn, limit_message_ids=mids)
    else:
        load_message_participants(conn)
    ensure_embeddings_table(conn)


_embedding_col_type: str | None = None


def _embedding_storage_sql(conn) -> str:
    global _embedding_col_type
    if _embedding_col_type is None:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT udt_name FROM information_schema.columns "
                "WHERE table_name = 'embeddings' AND column_name = 'embedding'"
            )
            row = cur.fetchone()
            _embedding_col_type = row[0] if row else "text"
    if _embedding_col_type == "vector":
        return (
            "INSERT INTO embeddings ("
            "thread_id, chunk_index, message_ids_in_chunk, "
            "chunk_text, token_count, embedding, embedding_model"
            ") VALUES (%s,%s,%s,%s,%s,%s::vector,%s)"
        )
    return (
        "INSERT INTO embeddings ("
        "thread_id, chunk_index, message_ids_in_chunk, "
        "chunk_text, token_count, embedding, embedding_model"
        ") VALUES (%s,%s,%s,%s,%s,%s,%s)"
    )


def store_embeddings(conn, rows):
    if not rows:
        return 0
    base = _embedding_storage_sql(conn)
    sql = base + " ON CONFLICT (thread_id, chunk_index) DO NOTHING"
    with conn.cursor() as cur:
        psycopg2.extras.execute_batch(cur, sql, rows, page_size=50)
    conn.commit()
    return len(rows)


def phase1_checks(conn):
    checks = [
        (
            "effective_body completeness (expect 0 empty)",
            "SELECT COUNT(*) FROM messages WHERE effective_body IS NULL OR LENGTH(TRIM(effective_body)) = 0",
            0,
        ),
        (
            "clean_body availability",
            "SELECT COUNT(*) FROM messages WHERE clean_body IS NOT NULL",
            None,
        ),
        (
            "thread_id completeness (expect 0 null)",
            "SELECT COUNT(*) FROM messages WHERE thread_id IS NULL",
            0,
        ),
    ]
    print("\n=== Phase 1: Data Quality ===")
    ok = True
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM messages;")
        total = cur.fetchone()[0]
        print(f"Total messages in DB: {total}")

        for name, sql, expected in checks:
            cur.execute(sql)
            val = cur.fetchone()[0]
            if expected is None:
                print(f"  {name}: {val}")
            else:
                good = val == expected
                status = "OK" if good else "FAIL"
                print(f"  {name}: {val} -> {status}")
                ok = ok and good
    return ok


def phase2_retrieval_tests():
    from retriever import answer_query
    import json

    test_queries = [
        "Who requested funding approval?",
        "Who discussed trading losses?",
        "What communication exists regarding contracts?",
        "invoice payment request approval",
        "LNG deal approval",
    ]

    print("\n=== Phase 2: Retrieval Quality Tests ===")
    issues = []

    for q in test_queries:
        print(f"\n--- Query: {q}")
        result = answer_query(q, use_llm=False, top_k=5)
        evidence = result.get("evidence", [])

        if not evidence:
            print("  WARNING: No evidence retrieved")
            issues.append(f"No evidence for: {q}")
            continue

        required = [
            "message_id", "sender", "sender_email", "receiver", "receiver_email",
            "sent_date", "thread_id", "thread_subject", "chunk_index",
            "chunk_text", "snippet", "relevance_score",
        ]
        for i, ev in enumerate(evidence[:3], 1):
            missing = [k for k in required if not ev.get(k) and ev.get(k) != 0]
            score = ev.get("relevance_score", 0)
            print(
                f"  [{i}] MSG{ev.get('message_id')} score={score:.4f} "
                f"from={ev.get('sender')} to={ev.get('receiver')} "
                f"subject={str(ev.get('thread_subject', ''))[:50]}"
            )
            if missing:
                print(f"       MISSING FIELDS: {missing}")
                issues.append(f"{q} evidence #{i} missing {missing}")
            if score < 0.2:
                print("       LOW relevance score")
                issues.append(f"{q} low score {score}")

        top_score = evidence[0].get("relevance_score", 0)
        if top_score < 0.15:
            issues.append(f"{q}: top score too low ({top_score})")

    print("\n=== Phase 2 Summary ===")
    if issues:
        print("Issues found:")
        for item in issues[:20]:
            print(f"  - {item}")
        print("\nRecommendations:")
        print("  - Reject multi-thread merging (59% single-message threads)")
        print("  - Keep Rule B splits for threads >2000 tokens or >10 messages")
        print("  - Ensure chunk headers include sender/receiver/subject for context")
    else:
        print("All test queries passed field completeness checks.")
    return issues


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase1", action="store_true", help="Run data quality checks")
    parser.add_argument("--phase2", action="store_true", help="Run retrieval quality tests")
    parser.add_argument("--load", action="store_true", help="Load CSV data (INSERT only, skip existing PKs)")
    parser.add_argument("--limit", type=int, default=None, help="Load only N messages from CSV")
    args = parser.parse_args()

    conn = get_conn()
    try:
        if args.load:
            load_all_data(conn, limit=args.limit)
            phase1_checks(conn)
            return

        if args.phase1:
            setup_extensions(conn)
            ok = phase1_checks(conn)
            sys.exit(0 if ok else 1)

        if args.phase2:
            phase2_retrieval_tests()
            return

        parser.print_help()
    finally:
        conn.close()


if __name__ == "__main__":
    main()
