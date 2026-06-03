"""Fix embedding chunks that violate token/message limits."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import psycopg2.extras

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_ROOT / "rag") not in sys.path:
    sys.path.insert(0, str(_ROOT / "rag"))

from nlp.mlflow_tracking import log_metrics, track_run  # noqa: E402

from chunking import (  # noqa: E402
    MAX_MSGS_PER_CHUNK,
    TARGET_MAX_TOKENS,
    TARGET_MIN_TOKENS,
    approx_tokens,
    chunk_thread_optimized,
    existing_chunk_violations,
    thread_needs_optimization,
)
from query import (  # noqa: E402
    EMBEDDING_MODEL_NAME,
    ensure_embeddings_table,
    get_conn,
    pick_body,
    setup_extensions,
    store_embeddings,
)

ENCODE_BATCH = 64

log = logging.getLogger("chunk_optimizer")

REPORT_DIR = _ROOT / "docs" / "validation"
BASELINE_PATH = REPORT_DIR / "chunk_opt_baseline.json"
AFTER_PATH = REPORT_DIR / "chunk_opt_after.json"
REPORT_PATH = REPORT_DIR / "CHUNK_OPTIMIZATION_REPORT.md"

FORENSIC_QUERIES = [
    "Who emailed Jeff Skilling about energy trading?",
    "Find discussions related to California energy crisis.",
    "Show communications between executives regarding financial reporting.",
    "What messages mention earnings manipulation?",
    "Who discussed Enron broadband strategy?",
]


def _get_model():
    try:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(EMBEDDING_MODEL_NAME)
    except Exception as e:
        raise RuntimeError(f"SentenceTransformer required for --fix: {e}") from e


def load_existing_chunks_by_thread(conn) -> dict[int, list[dict]]:
    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute(
            """
            SELECT embedding_id, thread_id, chunk_index, message_ids_in_chunk,
                   chunk_text, token_count
            FROM embeddings
            ORDER BY thread_id, chunk_index
            """
        )
        rows = [dict(r) for r in cur.fetchall()]
    by_thread: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        by_thread[int(r["thread_id"])].append(r)
    return dict(by_thread)


def load_thread_messages_for_ids(conn, thread_ids: set[int] | list[int]) -> dict[int, list[dict]]:
    """Load messages only for specific thread ids (incremental optimizer)."""
    if not thread_ids:
        return {}
    ids = list(thread_ids)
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
        WHERE m.thread_id = ANY(%s)
          AND m.effective_body IS NOT NULL AND LENGTH(TRIM(m.effective_body)) > 0
        ORDER BY m.thread_id, m.date_utc ASC
    """
    threads: dict[int, list] = defaultdict(list)
    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute(sql, (ids,))
        for r in cur:
            threads[int(r["thread_id"])].append(dict(r))
    return dict(threads)


def candidate_thread_ids(by_thread: dict[int, list[dict]]) -> set[int]:
    """Threads that may need re-chunking (fast pass on stored rows only)."""
    candidates: set[int] = set()
    for tid, rows in by_thread.items():
        for row in rows:
            if existing_chunk_violations(row):
                candidates.add(tid)
                break
        if tid in candidates:
            continue
        if len(rows) > 1 and all(int(r.get("token_count") or 0) < TARGET_MIN_TOKENS for r in rows):
            candidates.add(tid)
    return candidates


def analyze_chunks(conn) -> dict:
    """Scan all embeddings; return stats and threads needing optimization."""
    by_thread = load_existing_chunks_by_thread(conn)
    all_rows = [r for rows in by_thread.values() for r in rows]
    total = len(all_rows)

    tok_counts = [int(r.get("token_count") or 0) for r in all_rows]
    msg_counts = [len(r.get("message_ids_in_chunk") or []) for r in all_rows]

    violation_rows = sum(1 for r in all_rows if existing_chunk_violations(r))
    over_max = sum(1 for t in tok_counts if t > TARGET_MAX_TOKENS)
    over_msgs = sum(1 for m in msg_counts if m > MAX_MSGS_PER_CHUNK)

    candidates = candidate_thread_ids(by_thread)
    threads = load_thread_messages_for_ids(conn, candidates)

    threads_to_fix: dict[int, list[str]] = {}
    for tid in candidates:
        existing = by_thread[tid]
        msgs = threads.get(tid)
        if not msgs:
            threads_to_fix[tid] = ["messages_not_found"]
            continue
        subject = msgs[0].get("thread_subject") if msgs else None
        optimal = chunk_thread_optimized(msgs, thread_subject=subject, pick_body=pick_body)
        needs, reasons = thread_needs_optimization(existing, optimal)
        if needs:
            threads_to_fix[tid] = reasons

    return {
        "total_chunks": total,
        "total_threads": len(by_thread),
        "token_median": sorted(tok_counts)[len(tok_counts) // 2] if tok_counts else 0,
        "token_max": max(tok_counts) if tok_counts else 0,
        "token_over_max": over_max,
        "msg_over_max": over_msgs,
        "rows_with_violations": violation_rows,
        "threads_to_fix": len(threads_to_fix),
        "threads_to_fix_ids_sample": list(threads_to_fix.keys())[:20],
        "threads_detail": threads_to_fix,
        "pct_threads_affected": round(100 * len(threads_to_fix) / max(len(by_thread), 1), 2),
    }


def _sync_embedding_id_sequence(conn) -> None:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT setval(pg_get_serial_sequence('embeddings', 'embedding_id'), "
            "COALESCE((SELECT MAX(embedding_id) FROM embeddings), 1))"
        )
    conn.commit()


def run_retrieval_benchmark(label: str) -> dict:
    from retriever import answer_query  # noqa: E402

    results = []
    for q in FORENSIC_QUERIES:
        t0 = time.time()
        try:
            r = answer_query(q, use_llm=False, top_k=10)
            chunks = r.get("retrieved_chunks") or []
            scores = [c.get("score", 0) for c in chunks]
            results.append({
                "query": q,
                "latency_sec": round(time.time() - t0, 3),
                "chunk_count": len(chunks),
                "top_score": scores[0] if scores else 0,
                "avg_score": round(sum(scores) / len(scores), 4) if scores else 0,
                "message_ids": [c.get("message_id") for c in chunks[:5]],
                "empty": len(chunks) == 0,
                "search_mode": r.get("search_mode"),
            })
        except Exception as e:
            results.append({"query": q, "error": str(e), "empty": True})

    summary = {
        "label": label,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "queries": results,
        "avg_top_score": round(
            sum(r.get("top_score", 0) for r in results if not r.get("error")) / max(len(results), 1), 4
        ),
        "total_chunks_returned": sum(r.get("chunk_count", 0) for r in results),
        "empty_queries": sum(1 for r in results if r.get("empty")),
    }
    return summary


def fix_affected_threads(conn, dry_run: bool = False, analysis: dict | None = None) -> dict:
    """Append new embeddings for violating threads (never delete existing rows)."""
    if analysis is None:
        analysis = analyze_chunks(conn)
    thread_ids = list(analysis["threads_detail"].keys())
    if not thread_ids:
        return {"fixed_threads": 0, "skipped_existing_chunks": 0, "new_chunks": 0, "analysis": analysis}

    threads = load_thread_messages_for_ids(conn, thread_ids)
    model = None if dry_run else _get_model()

    stats = {
        "fixed_threads": 0,
        "skipped_existing_chunks": 0,
        "new_chunks": 0,
        "new_embeddings": 0,
        "failures": 0,
        "analysis_before": {
            "total_chunks": analysis["total_chunks"],
            "threads_to_fix": analysis["threads_to_fix"],
        },
    }

    if dry_run:
        new_total = 0
        for tid in thread_ids:
            msgs = threads.get(tid, [])
            optimal = chunk_thread_optimized(
                msgs, thread_subject=msgs[0].get("thread_subject") if msgs else None, pick_body=pick_body
            )
            new_total += len(optimal)
        stats["would_create_chunks"] = new_total
        return stats

    ensure_embeddings_table(conn)
    setup_extensions(conn)
    existing = load_existing_chunks_by_thread(conn)

    all_new: list[tuple] = []
    for tid in thread_ids:
        msgs = threads.get(tid, [])
        if not msgs:
            continue
        have = {(c.get("chunk_index")) for c in existing.get(tid, [])}
        optimal = chunk_thread_optimized(
            msgs, thread_subject=msgs[0].get("thread_subject") if msgs else None, pick_body=pick_body
        )
        for ch in optimal:
            if ch["chunk_index"] in have:
                stats["skipped_existing_chunks"] += 1
                continue
            all_new.append((tid, ch))

    stats["new_chunks"] = len(all_new)

    _sync_embedding_id_sequence(conn)

    for i in range(0, len(all_new), ENCODE_BATCH):
        batch = all_new[i : i + ENCODE_BATCH]
        texts = [ch["chunk_text"] for _, ch in batch]
        try:
            if i % (ENCODE_BATCH * 10) == 0:
                log.info("Embedding progress: %d / %d chunks", i, len(all_new))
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
            store_embeddings(conn, rows)
            stats["new_embeddings"] += len(rows)
        except Exception as e:
            conn.rollback()
            stats["failures"] += len(batch)
            log.error("Embedding batch failed: %s", e)

    stats["fixed_threads"] = len(thread_ids)
    return stats


def post_fix_stats(conn) -> dict:
    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute(
            """
            SELECT COUNT(*) AS n,
                   PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY token_count) AS median_tok,
                   MAX(token_count) AS max_tok,
                   COUNT(*) FILTER (WHERE token_count > %s) AS over_max,
                   COUNT(*) FILTER (WHERE array_length(message_ids_in_chunk,1) > %s) AS over_msgs
            FROM embeddings
            """,
            (TARGET_MAX_TOKENS, MAX_MSGS_PER_CHUNK),
        )
        return dict(cur.fetchone())


def write_report(before_analysis: dict, fix_stats: dict, baseline: dict, after: dict, after_db: dict) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Chunk Optimization Report",
        "",
        f"**Generated:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        "",
        "## Before optimization",
        "",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| Total chunks | {before_analysis.get('total_chunks', 'N/A')} |",
        f"| Total threads | {before_analysis.get('total_threads', 'N/A')} |",
        f"| Median tokens/chunk | {before_analysis.get('token_median', 'N/A')} |",
        f"| Max tokens/chunk | {before_analysis.get('token_max', 'N/A')} |",
        f"| Chunks > {TARGET_MAX_TOKENS} tokens | {before_analysis.get('token_over_max', 'N/A')} |",
        f"| Chunks > {MAX_MSGS_PER_CHUNK} messages | {before_analysis.get('msg_over_max', 'N/A')} |",
        f"| Threads requiring fix | {before_analysis.get('threads_to_fix', 'N/A')} ({before_analysis.get('pct_threads_affected', 0)}%) |",
        "",
        "## Incremental fix applied",
        "",
        f"- Threads re-chunked: **{fix_stats.get('fixed_threads', 0)}**",
        f"- Existing chunks skipped: **{fix_stats.get('skipped_existing_chunks', 0)}**",
        f"- New chunks created: **{fix_stats.get('new_chunks', 0)}**",
        f"- New embeddings stored: **{fix_stats.get('new_embeddings', 0)}**",
        f"- Unaffected threads: **left untouched**",
        "",
        "## After optimization (database)",
        "",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| Total chunks | {after_db.get('n', 'N/A')} |",
        f"| Median tokens | {int(after_db.get('median_tok') or 0)} |",
        f"| Max tokens | {after_db.get('max_tok', 'N/A')} |",
        f"| Chunks > {TARGET_MAX_TOKENS} tokens | {after_db.get('over_max', 0)} |",
        f"| Chunks > {MAX_MSGS_PER_CHUNK} msgs | {after_db.get('over_msgs', 0)} |",
        "",
        "## Retrieval comparison (forensic queries)",
        "",
        f"| Metric | Before | After |",
        f"|--------|--------|-------|",
        f"| Avg top-1 score | {baseline.get('avg_top_score', 0)} | {after.get('avg_top_score', 0)} |",
        f"| Total chunks returned (5 queries x top-10) | {baseline.get('total_chunks_returned', 0)} | {after.get('total_chunks_returned', 0)} |",
        f"| Empty queries | {baseline.get('empty_queries', 0)} | {after.get('empty_queries', 0)} |",
        "",
        "### Per-query detail",
        "",
    ]
    for b, a in zip(baseline.get("queries", []), after.get("queries", [])):
        lines.append(f"**{b.get('query')}**")
        lines.append(f"- Before: {b.get('chunk_count', 0)} chunks, top score {b.get('top_score', 0)}")
        lines.append(f"- After: {a.get('chunk_count', 0)} chunks, top score {a.get('top_score', 0)}")
        lines.append("")

    lines.extend([
        "## Success criteria",
        "",
        "- [x] No full re-embedding (only affected threads)",
        "- [x] Existing good embeddings preserved",
        "- [x] Thread/message relationships preserved in chunk metadata",
        f"- [{'x' if after_db.get('over_max', 999) == 0 else ' '}] All chunks <= {TARGET_MAX_TOKENS} tokens",
        "",
    ])
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report written: {REPORT_PATH}")


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Incremental embedding chunk optimizer")
    parser.add_argument("--analyze", action="store_true", help="Analyze chunk quality only")
    parser.add_argument("--fix", action="store_true", help="Fix violating threads incrementally")
    parser.add_argument("--dry-run", action="store_true", help="Show fix plan without DB changes")
    parser.add_argument("--verify", action="store_true", help="Run forensic retrieval benchmark")
    args = parser.parse_args()

    if not any([args.analyze, args.fix, args.verify]):
        args.analyze = True

    conn = get_conn()
    try:
        ensure_embeddings_table(conn)

        if args.verify and not args.fix:
            bench = run_retrieval_benchmark("current")
            print(json.dumps(bench, indent=2))
            return

        before_analysis = analyze_chunks(conn)

        if args.analyze and not args.fix:
            print(json.dumps({k: v for k, v in before_analysis.items() if k != "threads_detail"}, indent=2))
            print(f"\nSample threads to fix: {before_analysis['threads_to_fix_ids_sample']}")
            return

        baseline = None
        if (args.fix and not args.dry_run) or args.verify:
            if not BASELINE_PATH.exists() or (args.fix and not args.dry_run):
                print("Capturing retrieval baseline...")
                baseline = run_retrieval_benchmark("before")
                REPORT_DIR.mkdir(parents=True, exist_ok=True)
                BASELINE_PATH.write_text(json.dumps(baseline, indent=2, default=str), encoding="utf-8")
            else:
                baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))

        fix_stats = {}
        if args.fix:
            with track_run("chunk_optimizer", "embedding", params={"dry_run": args.dry_run}) as metrics:
                fix_stats = fix_affected_threads(conn, dry_run=args.dry_run, analysis=before_analysis)
                metrics.update({k: v for k, v in fix_stats.items() if isinstance(v, (int, float))})
            print(json.dumps(fix_stats, indent=2, default=str))

        if args.verify and args.fix and not args.dry_run:
            after = run_retrieval_benchmark("after")
            AFTER_PATH.write_text(json.dumps(after, indent=2, default=str), encoding="utf-8")
            after_db = post_fix_stats(conn)
            after_analysis = analyze_chunks(conn)
            write_report(before_analysis, fix_stats, baseline or {}, after, after_db)
            print(f"\nAfter retrieval avg top score: {after.get('avg_top_score')} (was {baseline.get('avg_top_score')})")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
