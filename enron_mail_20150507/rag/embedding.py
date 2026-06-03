# Chunk threads and generate embeddings (database helpers in query module)
#
# Usage:
#   python embedding.py --analyze     # thread size distribution only
#   python embedding.py --limit 500   # sample run
#   python embedding.py             # full embedding pipeline

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import psycopg2.extras
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from observability.mlflow_manager import get_manager  # noqa: E402

from query import (
    EMBEDDING_MODEL_NAME,
    create_vector_index,
    embedded_thread_ids,
    ensure_embeddings_table,
    get_conn,
    load_all_data,
    phase1_checks,
    pick_body,
    setup_extensions,
    setup_base_tables,
    store_embeddings,
)

MAX_MSG_PER_CHUNK = 8
CHUNK_OVERLAP = 2
SMALL_MAX_TOKENS = 2000
SMALL_MAX_MSGS = 10
ENCODE_BATCH = 64


def approx_tokens(text):
    return max(1, len(text) // 4)


def format_date(dt):
    if dt is None:
        return "unknown"
    if hasattr(dt, "strftime"):
        return dt.strftime("%Y-%m-%d %H:%M")
    return str(dt)[:16]


def format_message_block(msg):
    sender = msg.get("sender_name") or "Unknown"
    sender_email = msg.get("sender_email") or "unknown"
    receiver = msg.get("receiver_names") or "Unknown"
    receiver_email = msg.get("receiver_emails") or "unknown"
    subject = msg.get("msg_subject") or msg.get("thread_subject") or "(no subject)"
    body = pick_body(msg.get("clean_body"), msg.get("effective_body"))

    return (
        f"From: {sender} <{sender_email}>\n"
        f"To: {receiver} <{receiver_email}>\n"
        f"Date: {format_date(msg.get('date_utc'))}\n"
        f"Subject: {subject}\n"
        f"Body:\n{body}\n"
        f"---\n"
    )


def chunk_thread(msgs, thread_subject=None):
    """Token-aware chunking (300-1000 tokens, max 4 messages per chunk)."""
    from chunking import chunk_thread_optimized

    return chunk_thread_optimized(msgs, thread_subject=thread_subject, pick_body=pick_body)


def _chunk_thread_legacy(msgs, thread_subject=None):
    subj = thread_subject
    if not subj or str(subj).strip() in ("", "NA", "nan", "None"):
        subj = msgs[0].get("thread_subject") if msgs else "(no subject)"

    blocks = []
    for m in msgs:
        m = dict(m)
        m["msg_subject"] = m.get("subject") or subj
        blocks.append({
            "message_id": m["message_id"],
            "text": format_message_block(m),
        })

    header = f"Thread ID: {msgs[0]['thread_id']}\nThread Subject: {subj}\n\n"
    full = header + "".join(b["text"] for b in blocks)
    n = len(blocks)
    tokens = approx_tokens(full)

    if tokens <= SMALL_MAX_TOKENS and n <= SMALL_MAX_MSGS:
        return [{
            "chunk_index": 1,
            "message_ids": [b["message_id"] for b in blocks],
            "chunk_text": full,
            "token_count": tokens,
        }]

    chunks = []
    step = max(1, MAX_MSG_PER_CHUNK - CHUNK_OVERLAP)
    idx = 1
    for start in range(0, n, step):
        window = blocks[start : start + MAX_MSG_PER_CHUNK]
        if not window:
            break
        text = header + "".join(b["text"] for b in window)
        chunks.append({
            "chunk_index": idx,
            "message_ids": [b["message_id"] for b in window],
            "chunk_text": text,
            "token_count": approx_tokens(text),
        })
        idx += 1
        if start + MAX_MSG_PER_CHUNK >= n:
            break
    return chunks


def load_thread_messages(conn, message_limit=None):
    sql = """
        SELECT
            m.message_id,
            m.thread_id,
            m.date_utc,
            m.sender_id,
            m.clean_body,
            m.effective_body,
            m.body_source,
            m.subject,
            COALESCE(sp.display_name, 'Unknown') AS sender_name,
            COALESCE(sp.email_address, sp.normalized_email, 'unknown') AS sender_email,
            COALESCE(t.subject, m.subject, '(no subject)') AS thread_subject,
            COALESCE(rn.names, 'Unknown') AS receiver_names,
            COALESCE(re.emails, 'unknown') AS receiver_emails
        FROM messages m
        LEFT JOIN participants sp ON m.sender_id = sp.participant_id
        LEFT JOIN threads t ON m.thread_id = t.thread_id
        LEFT JOIN LATERAL (
            SELECT string_agg(DISTINCT p.display_name, '; ' ORDER BY p.display_name) AS names
            FROM message_participants mp
            JOIN participants p ON mp.participant_id = p.participant_id
            WHERE mp.message_id = m.message_id AND mp.role = 'to'
        ) rn ON TRUE
        LEFT JOIN LATERAL (
            SELECT string_agg(DISTINCT COALESCE(p.email_address, p.normalized_email), '; ') AS emails
            FROM message_participants mp
            JOIN participants p ON mp.participant_id = p.participant_id
            WHERE mp.message_id = m.message_id AND mp.role = 'to'
        ) re ON TRUE
        WHERE m.effective_body IS NOT NULL AND LENGTH(TRIM(m.effective_body)) > 0
        ORDER BY m.thread_id, m.date_utc ASC
    """
    rows = []
    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute(sql)
        for r in cur:
            rows.append(dict(r))
            if message_limit and len(rows) >= message_limit:
                break

    threads = defaultdict(list)
    for r in rows:
        threads[r["thread_id"]].append(r)
    return dict(threads)


def analyze_thread_distribution(conn):
    threads = load_thread_messages(conn)
    msg_counts = []
    token_counts = []
    rule_a = 0
    rule_b = 0
    single = 0

    for tid, msgs in threads.items():
        n = len(msgs)
        full = "".join(format_message_block(m) for m in msgs)
        tok = approx_tokens(full)
        msg_counts.append(n)
        token_counts.append(tok)
        if n == 1:
            single += 1
        if tok <= SMALL_MAX_TOKENS and n <= SMALL_MAX_MSGS:
            rule_a += 1
        else:
            rule_b += 1

    msg_counts = np.array(msg_counts)
    token_counts = np.array(token_counts)

    print("\n=== Thread Size Distribution (from DB) ===")
    print(f"Threads: {len(threads)}")
    print(
        f"Messages/thread: min={msg_counts.min()} median={int(np.median(msg_counts))} "
        f"p90={int(np.percentile(msg_counts, 90))} max={msg_counts.max()}"
    )
    print(
        f"Tokens/thread: min={token_counts.min()} median={int(np.median(token_counts))} "
        f"p90={int(np.percentile(token_counts, 90))} max={token_counts.max()}"
    )
    print(f"Rule A (1 chunk): {rule_a}")
    print(f"Rule B (split): {rule_b}")
    print(f"Single-message threads: {single} ({100*single/len(threads):.1f}%)")
    print("\nChunking decision:")
    print("  - One thread = one chunk for ~96% of threads (Rule A)")
    print("  - Split large threads only (Rule B, max 8 msgs, overlap 2)")
    print("  - Rule C: single-message threads always embedded alone")
    print("  - REJECTED: merging multiple unrelated threads into one chunk")
    print(f"    ({single} single-message threads would lose semantic context)")


def run_embedding_pipeline(conn, message_limit=None, skip_load=False):
    """Incrementally embed threads (append-only: never delete existing embeddings)."""
    mgr = get_manager()
    stats = {
        "threads": 0,
        "threads_embedded": 0,
        "threads_skipped": 0,
        "chunks": 0,
        "stored": 0,
        "failures": 0,
        "chunk_count": 0,
        "total_tokens_embedded": 0,
    }

    with mgr.stage("embedding_pipeline", run_type="embedding"):
        with mgr.stage("text_collection", run_type="embedding"):
            if not skip_load and message_limit is None:
                print("Loading full dataset into PostgreSQL (append-only)...")
                load_all_data(conn)
            elif not skip_load and message_limit:
                print(f"Loading sample ({message_limit} messages, append-only)...")
                load_all_data(conn, limit=message_limit)
            else:
                setup_extensions(conn)
                setup_base_tables(conn)
                ensure_embeddings_table(conn)

        if not phase1_checks(conn):
            print("Phase 1 checks failed. Fix data before embedding.")
            sys.exit(1)

        ensure_embeddings_table(conn)
        already = embedded_thread_ids(conn)
        threads = load_thread_messages(conn, message_limit=message_limit)
        new_threads = {tid: msgs for tid, msgs in threads.items() if tid not in already}
        skipped_threads = len(threads) - len(new_threads)
        stats["threads"] = len(threads)
        stats["threads_embedded"] = len(new_threads)
        stats["threads_skipped"] = skipped_threads

        with mgr.stage("chunk_creation", run_type="embedding") as m:
            model = SentenceTransformer(EMBEDDING_MODEL_NAME)
            all_chunks = []
            for tid, msgs in new_threads.items():
                subject = msgs[0].get("thread_subject") if msgs else None
                chunks = chunk_thread(msgs, thread_subject=subject)
                for ch in chunks:
                    all_chunks.append((tid, ch))
            stats["chunk_count"] = len(all_chunks)
            stats["total_tokens_embedded"] = sum(ch["token_count"] for _, ch in all_chunks)
            m["chunk_count"] = float(len(all_chunks))
            m["chunk_creation_time"] = float(m.get("duration_sec", 0))

        with mgr.stage("embedding_api", run_type="embedding") as m:
            for i in tqdm(range(0, len(all_chunks), ENCODE_BATCH), desc="Embedding batches"):
                batch = all_chunks[i : i + ENCODE_BATCH]
                texts = [ch["chunk_text"] for _, ch in batch]
                try:
                    vectors = model.encode(texts, show_progress_bar=False)
                    rows = []
                    for j, (tid, ch) in enumerate(batch):
                        rows.append((
                            tid,
                            ch["chunk_index"],
                            ch["message_ids"],
                            ch["chunk_text"],
                            ch["token_count"],
                            str(vectors[j].tolist()),
                            EMBEDDING_MODEL_NAME,
                        ))
                    with mgr.database_op("insert_embeddings"):
                        store_embeddings(conn, rows)
                    stats["chunks"] += len(rows)
                    stats["stored"] += len(rows)
                except Exception as e:
                    stats["failures"] += len(batch)
                    print(f"Batch failed at offset {i}: {e}")
            m["embedding_api_time"] = float(m.get("duration_sec", 0))
            m["embeddings_created"] = float(stats["stored"])

        with mgr.stage("database_write", run_type="embedding"):
            create_vector_index(conn)

    mgr._log_metrics({k: float(v) for k, v in stats.items() if isinstance(v, (int, float))})
    print(
        f"\nDone. threads={stats['threads']} embedded={stats['threads_embedded']} "
        f"skipped={stats['threads_skipped']} chunks={stats['chunks']} "
        f"stored={stats['stored']} failures={stats['failures']}"
    )
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--analyze", action="store_true", help="Print thread distribution only")
    parser.add_argument("--limit", type=int, default=None, help="Only process N messages")
    parser.add_argument("--embed-only", action="store_true", help="Skip CSV load, embed only new threads")
    args = parser.parse_args()

    conn = get_conn()
    try:
        if args.analyze:
            setup_extensions(conn)
            setup_base_tables(conn)
            analyze_thread_distribution(conn)
            return

        run_embedding_pipeline(
            conn,
            message_limit=args.limit,
            skip_load=args.embed_only,
        )
    finally:
        conn.close()


if __name__ == "__main__":
    main()
