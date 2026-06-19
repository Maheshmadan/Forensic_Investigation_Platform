# Chunk threads and generate embeddings (database helpers in query module)
#
# Usage:
#   python embedding.py --analyze     # thread size distribution only
#   python embedding.py --limit 500   # sample run
#   python embedding.py             # full embedding pipeline

import argparse
import sys
from pathlib import Path

import numpy as np
import psycopg2.extras
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from observability.tracker import get_tracker  # noqa: E402

from chunking import (
    MAX_MSGS_PER_CHUNK,
    TARGET_MAX_TOKENS,
    TARGET_MIN_TOKENS,
    approx_tokens,
    chunk_thread,
    format_message_block,
)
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

ENCODE_BATCH = 64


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

    threads = {}
    for r in rows:
        tid = r["thread_id"]
        if tid not in threads:
            threads[tid] = []
        threads[tid].append(r)
    return threads


def analyze_thread_distribution(conn):
    threads = load_thread_messages(conn)
    msg_counts = []
    thread_token_counts = []
    chunk_token_counts = []
    single = 0
    multi_chunk_threads = 0

    for tid, msgs in threads.items():
        n = len(msgs)
        msg_counts.append(n)
        if n == 1:
            single += 1
        full = "".join(format_message_block(m, pick_body=pick_body) for m in msgs)
        thread_token_counts.append(approx_tokens(full))
        chunks = chunk_thread(msgs, thread_subject=msgs[0].get("thread_subject"), pick_body=pick_body)
        if len(chunks) > 1:
            multi_chunk_threads += 1
        chunk_token_counts.extend(int(c["token_count"]) for c in chunks)

    msg_counts = np.array(msg_counts)
    thread_token_counts = np.array(thread_token_counts)
    chunk_token_counts = np.array(chunk_token_counts) if chunk_token_counts else np.array([0])

    print("\n=== Thread Size Distribution (from DB) ===")
    print(f"Threads: {len(threads)}")
    print(
        f"Messages/thread: min={msg_counts.min()} median={int(np.median(msg_counts))} "
        f"p90={int(np.percentile(msg_counts, 90))} max={msg_counts.max()}"
    )
    print(
        f"Tokens/thread (raw): min={thread_token_counts.min()} "
        f"median={int(np.median(thread_token_counts))} "
        f"p90={int(np.percentile(thread_token_counts, 90))} max={thread_token_counts.max()}"
    )
    print(f"Single-message threads: {single} ({100*single/len(threads):.1f}%)")
    print(f"Threads split into multiple chunks: {multi_chunk_threads}")
    print(
        f"Chunk tokens: min={chunk_token_counts.min()} median={int(np.median(chunk_token_counts))} "
        f"p90={int(np.percentile(chunk_token_counts, 90))} max={chunk_token_counts.max()}"
    )
    print("\nChunking strategy (chunking.py):")
    print(f"  - Target {TARGET_MIN_TOKENS}–{TARGET_MAX_TOKENS} tokens per chunk")
    print(f"  - Max {MAX_MSGS_PER_CHUNK} messages per chunk")
    print("  - Oversized bodies split before packing; undersized neighbors merged when safe")


def run_embedding_pipeline(conn, message_limit=None, skip_load=False):
    """Incrementally embed threads (append-only: never delete existing embeddings)."""
    tracker = get_tracker()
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

    with tracker.stage("embedding_pipeline", run_type="embedding"):
        with tracker.stage("text_collection", run_type="embedding"):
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

        with tracker.stage("chunk_creation", run_type="embedding") as m:
            model = SentenceTransformer(EMBEDDING_MODEL_NAME)
            all_chunks = []
            for tid, msgs in new_threads.items():
                subject = msgs[0].get("thread_subject") if msgs else None
                chunks = chunk_thread(msgs, thread_subject=subject, pick_body=pick_body)
                for ch in chunks:
                    all_chunks.append((tid, ch))
            stats["chunk_count"] = len(all_chunks)
            stats["total_tokens_embedded"] = sum(ch["token_count"] for _, ch in all_chunks)
            m["chunk_count"] = float(len(all_chunks))

        with tracker.stage("embedding_api", run_type="embedding") as m:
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
                    with tracker.database_op("insert_embeddings"):
                        store_embeddings(conn, rows)
                    stats["chunks"] += len(rows)
                    stats["stored"] += len(rows)
                except Exception as e:
                    stats["failures"] += len(batch)
                    print(f"Batch failed at offset {i}: {e}")
            m["embeddings_created"] = float(stats["stored"])

        with tracker.stage("database_write", run_type="embedding"):
            create_vector_index(conn)

    tracker._log_metrics({k: float(v) for k, v in stats.items() if isinstance(v, (int, float))})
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
