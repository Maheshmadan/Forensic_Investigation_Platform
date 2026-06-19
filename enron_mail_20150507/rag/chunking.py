"""Thread chunking for RAG - target 300-1000 tokens, max 4 msgs per chunk."""


import re

# Recommended forensic RAG chunk bounds
TARGET_MIN_TOKENS = 300
TARGET_MAX_TOKENS = 1000
MAX_MSGS_PER_CHUNK = 4
SPLIT_BODY_TARGET_TOKENS = 800  # per part when splitting a huge message body

# Legacy thresholds (used to detect violations in existing embeddings)
LEGACY_MAX_TOKENS = 2000
LEGACY_MAX_MSGS = 10


def approx_tokens(text):
    return max(1, len(text) // 4)


def format_date(dt):
    if dt is None:
        return "unknown"
    if hasattr(dt, "strftime"):
        return dt.strftime("%Y-%m-%d %H:%M")
    return str(dt)[:16]


def format_message_block(msg, pick_body):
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


def _split_text_by_size(text, max_tokens):
    max_chars = max_tokens * 4
    text = text.strip()
    if not text or approx_tokens(text) <= max_tokens:
        return [text] if text else [""]

    parts = []
    paragraphs = re.split(r"\n\s*\n", text)
    buf = ""
    for para in paragraphs:
        candidate = f"{buf}\n\n{para}".strip() if buf else para
        if len(candidate) <= max_chars:
            buf = candidate
            continue
        if buf:
            parts.append(buf)
            buf = ""
        if len(para) <= max_chars:
            buf = para
            continue
        sentences = re.split(r"(?<=[.!?])\s+", para)
        sent_buf = ""
        for sent in sentences:
            cand = f"{sent_buf} {sent}".strip() if sent_buf else sent
            if len(cand) <= max_chars:
                sent_buf = cand
            else:
                if sent_buf:
                    parts.append(sent_buf)
                if len(sent) <= max_chars:
                    sent_buf = sent
                else:
                    for i in range(0, len(sent), max_chars):
                        parts.append(sent[i : i + max_chars])
                    sent_buf = ""
        if sent_buf:
            buf = sent_buf
    if buf:
        parts.append(buf)
    return parts or [text[:max_chars]]


def _message_units(msg, thread_header, pick_body):
    """One or more embeddable units from a single message."""
    mid = msg["message_id"]
    block = format_message_block(msg, pick_body=pick_body)
    tokens = approx_tokens(block)

    if tokens <= TARGET_MAX_TOKENS:
        text = (thread_header + block) if thread_header else block
        return [{
            "message_id": mid,
            "part_index": 1,
            "part_count": 1,
            "text": text,
            "token_count": approx_tokens(text),
            "include_header": bool(thread_header),
        }]

    sender = msg.get("sender_name") or "Unknown"
    sender_email = msg.get("sender_email") or "unknown"
    receiver = msg.get("receiver_names") or "Unknown"
    receiver_email = msg.get("receiver_emails") or "unknown"
    subject = msg.get("msg_subject") or msg.get("thread_subject") or "(no subject)"
    body = pick_body(msg.get("clean_body"), msg.get("effective_body"))
    meta = (
        f"From: {sender} <{sender_email}>\n"
        f"To: {receiver} <{receiver_email}>\n"
        f"Date: {format_date(msg.get('date_utc'))}\n"
        f"Subject: {subject}\n"
        f"Body (part {{part}}/{{total}}):\n"
    )
    body_parts = _split_text_by_size(body, SPLIT_BODY_TARGET_TOKENS)
    total = len(body_parts)
    units = []
    for i, bp in enumerate(body_parts, start=1):
        meta_line = meta.format(part=i, total=total)
        text = (thread_header if i == 1 else "") + meta_line + bp + "\n---\n"
        units.append({
            "message_id": mid,
            "part_index": i,
            "part_count": total,
            "text": text,
            "token_count": approx_tokens(text),
            "include_header": i == 1,
        })
    return units


def chunk_thread_optimized(msgs, pick_body, thread_subject=None):
    """Build optimized chunks for one thread (chronological order preserved)."""
    if not msgs:
        return []

    subj = thread_subject
    if not subj or str(subj).strip() in ("", "NA", "nan", "None"):
        subj = msgs[0].get("thread_subject") if msgs else "(no subject)"

    from query import format_thread_id

    thread_header = (
        f"Thread ID: {format_thread_id(msgs[0]['thread_id'])}\nThread Subject: {subj}\n\n"
    )

    units = []
    header_used = False
    for m in msgs:
        m = dict(m)
        m["msg_subject"] = m.get("subject") or subj
        for u in _message_units(m, thread_header if not header_used else "", pick_body=pick_body):
            if u.get("include_header"):
                header_used = True
            units.append(u)

    packed = []
    current_units = []
    current_msgs = set()
    current_tokens = 0

    def flush():
        nonlocal current_units, current_msgs, current_tokens
        if not current_units:
            return
        text = "".join(u["text"] for u in current_units)
        packed.append({
            "chunk_index": len(packed) + 1,
            "message_ids": sorted(current_msgs),
            "chunk_text": text,
            "token_count": approx_tokens(text),
        })
        current_units = []
        current_msgs = set()
        current_tokens = 0

    for u in units:
        u_tokens = u["token_count"]
        u_msg = u["message_id"]
        new_msgs = len(current_msgs | {u_msg})
        new_tokens = current_tokens + u_tokens

        if current_units and (
            new_tokens > TARGET_MAX_TOKENS or new_msgs > MAX_MSGS_PER_CHUNK
        ):
            flush()

        current_units.append(u)
        current_msgs.add(u_msg)
        current_tokens = sum(x["token_count"] for x in current_units)

    flush()

    merged = []
    i = 0
    while i < len(packed):
        ch = packed[i]
        if (
            ch["token_count"] < TARGET_MIN_TOKENS
            and i + 1 < len(packed)
            and ch["token_count"] + packed[i + 1]["token_count"] <= TARGET_MAX_TOKENS
            and len(set(ch["message_ids"]) | set(packed[i + 1]["message_ids"])) <= MAX_MSGS_PER_CHUNK
        ):
            nxt = packed[i + 1]
            combined_text = ch["chunk_text"] + nxt["chunk_text"]
            merged.append({
                "chunk_index": 0,
                "message_ids": sorted(set(ch["message_ids"]) | set(nxt["message_ids"])),
                "chunk_text": combined_text,
                "token_count": approx_tokens(combined_text),
            })
            i += 2
        else:
            merged.append(ch)
            i += 1

    for idx, ch in enumerate(merged, start=1):
        ch["chunk_index"] = idx
    return merged


def existing_chunk_violations(row):
    """Return violation reasons for a stored embedding row."""
    reasons = []
    tok = int(row.get("token_count") or approx_tokens(str(row.get("chunk_text") or "")))
    msg_ids = row.get("message_ids_in_chunk") or []
    n_msg = len(msg_ids)
    if tok > TARGET_MAX_TOKENS:
        reasons.append(f"tokens={tok}>{TARGET_MAX_TOKENS}")
    if n_msg > MAX_MSGS_PER_CHUNK:
        reasons.append(f"messages={n_msg}>{MAX_MSGS_PER_CHUNK}")
    if tok > LEGACY_MAX_TOKENS:
        reasons.append(f"legacy_oversize={tok}")
    if n_msg > LEGACY_MAX_MSGS:
        reasons.append(f"legacy_msg_count={n_msg}")
    return reasons


def chunks_fingerprint(chunks, key_message_ids="message_ids"):
    """Comparable signature for current vs optimal chunk layouts."""
    sig = []
    for ch in sorted(chunks, key=lambda c: c.get("chunk_index", 0)):
        ids = tuple(sorted(ch.get(key_message_ids) or ch.get("message_ids_in_chunk") or []))
        tok = int(ch.get("token_count") or 0)
        sig.append((ids, tok // 100))
    return tuple(sig)


def thread_needs_optimization(existing_rows, optimal):
    """Decide if a thread's stored chunks should be replaced."""
    reasons = []
    for row in existing_rows:
        reasons.extend(existing_chunk_violations(row))

    if chunks_fingerprint(existing_rows, key_message_ids="message_ids_in_chunk") != chunks_fingerprint(
        optimal, key_message_ids="message_ids"
    ):
        reasons.append("layout_differs_from_optimal")

    if len(existing_rows) > 1:
        for row in existing_rows:
            tok = int(row.get("token_count") or 0)
            if tok < TARGET_MIN_TOKENS:
                reasons.append(f"undersized_chunk={tok}")

    return (len(reasons) > 0, sorted(set(reasons)))


def chunk_thread(msgs, pick_body, thread_subject=None):
    """Primary chunking entry point used by embedding and maintenance tools."""
    return chunk_thread_optimized(msgs, pick_body, thread_subject=thread_subject)


# ---------------------------------------------------------------------------
# Incremental maintenance for stored embeddings
# ---------------------------------------------------------------------------

import argparse
import json
import logging
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import psycopg2.extras

_CHUNK_ROOT = Path(__file__).resolve().parents[1]
if str(_CHUNK_ROOT) not in sys.path:
    sys.path.insert(0, str(_CHUNK_ROOT))
if str(_CHUNK_ROOT / "rag") not in sys.path:
    sys.path.insert(0, str(_CHUNK_ROOT / "rag"))

_log = logging.getLogger("chunking")

REPORT_DIR = _CHUNK_ROOT / "docs" / "validation"
BASELINE_PATH = REPORT_DIR / "chunk_opt_baseline.json"
AFTER_PATH = REPORT_DIR / "chunk_opt_after.json"
REPORT_PATH = REPORT_DIR / "CHUNK_OPTIMIZATION_REPORT.md"
ENCODE_BATCH = 64

FORENSIC_QUERIES = [
    "Who emailed Jeff Skilling about energy trading?",
    "Find discussions related to California energy crisis.",
    "Show communications between executives regarding financial reporting.",
    "What messages mention earnings manipulation?",
    "Who discussed Enron broadband strategy?",
]


def _get_embedding_model():
    from query import EMBEDDING_MODEL_NAME

    try:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(EMBEDDING_MODEL_NAME)
    except Exception as e:
        raise RuntimeError(f"SentenceTransformer required for --fix: {e}") from e


def load_existing_chunks_by_thread(conn):
    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute(
            """
            SELECT embedding_id, thread_id, chunk_index, message_ids_in_chunk,
                   chunk_text, token_count
            FROM embeddings
            ORDER BY thread_id, chunk_index
            """
        )
        rows = []
        for r in cur.fetchall():
            rows.append(dict(r))
    by_thread = defaultdict(list)
    for r in rows:
        by_thread[int(r["thread_id"])].append(r)
    return dict(by_thread)


def load_thread_messages_for_ids(conn, thread_ids):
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
    threads = defaultdict(list)
    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute(sql, (ids,))
        for r in cur:
            threads[int(r["thread_id"])].append(dict(r))
    return dict(threads)


def candidate_thread_ids(by_thread):
    candidates = set()
    for tid, rows in by_thread.items():
        for row in rows:
            if existing_chunk_violations(row):
                candidates.add(tid)
                break
        if tid in candidates:
            continue
        if len(rows) > 1:
            all_small = True
            for r in rows:
                if int(r.get("token_count") or 0) >= TARGET_MIN_TOKENS:
                    all_small = False
                    break
            if all_small:
                candidates.add(tid)
    return candidates


def analyze_stored_chunks(conn):
    by_thread = load_existing_chunks_by_thread(conn)
    all_rows = []
    for rows in by_thread.values():
        for r in rows:
            all_rows.append(r)
    total = len(all_rows)

    tok_counts = []
    msg_counts = []
    for r in all_rows:
        tok_counts.append(int(r.get("token_count") or 0))
        msg_counts.append(len(r.get("message_ids_in_chunk") or []))

    violation_rows = 0
    for r in all_rows:
        if existing_chunk_violations(r):
            violation_rows += 1
    over_max = 0
    for t in tok_counts:
        if t > TARGET_MAX_TOKENS:
            over_max += 1
    over_msgs = 0
    for m in msg_counts:
        if m > MAX_MSGS_PER_CHUNK:
            over_msgs += 1

    from query import pick_body

    candidates = candidate_thread_ids(by_thread)
    threads = load_thread_messages_for_ids(conn, candidates)

    threads_to_fix = {}
    for tid in candidates:
        existing = by_thread[tid]
        msgs = threads.get(tid)
        if not msgs:
            threads_to_fix[tid] = ["messages_not_found"]
            continue
        subject = msgs[0].get("thread_subject") if msgs else None
        optimal = chunk_thread(msgs, pick_body, thread_subject=subject)
        needs, reasons = thread_needs_optimization(existing, optimal)
        if needs:
            threads_to_fix[tid] = reasons

    if tok_counts:
        token_median = sorted(tok_counts)[len(tok_counts) // 2]
        token_max = max(tok_counts)
    else:
        token_median = 0
        token_max = 0

    sample_ids = []
    for k in list(threads_to_fix.keys())[:20]:
        sample_ids.append(k)

    return {
        "total_chunks": total,
        "total_threads": len(by_thread),
        "token_median": token_median,
        "token_max": token_max,
        "token_over_max": over_max,
        "msg_over_max": over_msgs,
        "rows_with_violations": violation_rows,
        "threads_to_fix": len(threads_to_fix),
        "threads_to_fix_ids_sample": sample_ids,
        "threads_detail": threads_to_fix,
        "pct_threads_affected": round(100 * len(threads_to_fix) / max(len(by_thread), 1), 2),
    }


def _sync_embedding_id_sequence(conn):
    with conn.cursor() as cur:
        cur.execute(
            "SELECT setval(pg_get_serial_sequence('embeddings', 'embedding_id'), "
            "COALESCE((SELECT MAX(embedding_id) FROM embeddings), 1))"
        )
    conn.commit()


def run_retrieval_benchmark(label):
    from retriever import answer_query

    results = []
    for q in FORENSIC_QUERIES:
        t0 = time.time()
        try:
            r = answer_query(q, use_llm=False, top_k=10)
            chunks = r.get("retrieved_chunks") or []
            scores = []
            for c in chunks:
                scores.append(c.get("score", 0))
            top_score = scores[0] if scores else 0
            if scores:
                avg_score = round(sum(scores) / len(scores), 4)
            else:
                avg_score = 0
            msg_ids = []
            for c in chunks[:5]:
                msg_ids.append(c.get("message_id"))
            results.append({
                "query": q,
                "latency_sec": round(time.time() - t0, 3),
                "chunk_count": len(chunks),
                "top_score": top_score,
                "avg_score": avg_score,
                "message_ids": msg_ids,
                "empty": len(chunks) == 0,
                "search_mode": r.get("search_mode"),
            })
        except Exception as e:
            results.append({"query": q, "error": str(e), "empty": True})

    ok_results = [r for r in results if not r.get("error")]
    if ok_results:
        avg_top = round(sum(r.get("top_score", 0) for r in ok_results) / len(ok_results), 4)
    else:
        avg_top = 0.0

    total_chunks = 0
    empty_count = 0
    for r in results:
        total_chunks += r.get("chunk_count", 0)
        if r.get("empty"):
            empty_count += 1

    return {
        "label": label,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "queries": results,
        "avg_top_score": avg_top,
        "total_chunks_returned": total_chunks,
        "empty_queries": empty_count,
    }


def fix_oversized_chunks(conn, dry_run=False, analysis=None):
    from query import (
        EMBEDDING_MODEL_NAME,
        ensure_embeddings_table,
        pick_body,
        setup_extensions,
        store_embeddings,
    )

    if analysis is None:
        analysis = analyze_stored_chunks(conn)
    thread_ids = list(analysis["threads_detail"].keys())
    if not thread_ids:
        return {"fixed_threads": 0, "skipped_existing_chunks": 0, "new_chunks": 0, "analysis": analysis}

    threads = load_thread_messages_for_ids(conn, thread_ids)
    if dry_run:
        model = None
    else:
        model = _get_embedding_model()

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
            if msgs:
                subj = msgs[0].get("thread_subject")
            else:
                subj = None
            optimal = chunk_thread(msgs, pick_body, thread_subject=subj)
            new_total += len(optimal)
        stats["would_create_chunks"] = new_total
        return stats

    ensure_embeddings_table(conn)
    setup_extensions(conn)
    existing = load_existing_chunks_by_thread(conn)

    all_new = []
    for tid in thread_ids:
        msgs = threads.get(tid, [])
        if not msgs:
            continue
        have = set()
        for c in existing.get(tid, []):
            have.add(c.get("chunk_index"))
        if msgs:
            subj = msgs[0].get("thread_subject")
        else:
            subj = None
        optimal = chunk_thread(msgs, pick_body, thread_subject=subj)
        for ch in optimal:
            if ch["chunk_index"] in have:
                stats["skipped_existing_chunks"] += 1
                continue
            all_new.append((tid, ch))

    stats["new_chunks"] = len(all_new)
    _sync_embedding_id_sequence(conn)

    for i in range(0, len(all_new), ENCODE_BATCH):
        batch = all_new[i : i + ENCODE_BATCH]
        texts = []
        for _, ch in batch:
            texts.append(ch["chunk_text"])
        try:
            if i % (ENCODE_BATCH * 10) == 0:
                _log.info("Embedding progress: %d / %d chunks", i, len(all_new))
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
            _log.error("Embedding batch failed: %s", e)

    stats["fixed_threads"] = len(thread_ids)
    return stats


def post_fix_stats(conn):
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


def write_optimization_report(before_analysis, fix_stats, baseline, after, after_db):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Chunk Optimization Report",
        "",
        f"**Generated:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        "",
        "## Before optimization",
        "",
        "| Metric | Value |",
        "|--------|-------|",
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
        "",
        "## After optimization (database)",
        "",
        "| Metric | Value |",
        "|--------|-------|",
        f"| Total chunks | {after_db.get('n', 'N/A')} |",
        f"| Median tokens | {int(after_db.get('median_tok') or 0)} |",
        f"| Max tokens | {after_db.get('max_tok', 'N/A')} |",
        f"| Chunks > {TARGET_MAX_TOKENS} tokens | {after_db.get('over_max', 0)} |",
        f"| Chunks > {MAX_MSGS_PER_CHUNK} msgs | {after_db.get('over_msgs', 0)} |",
        "",
        "## Retrieval comparison",
        "",
        f"| Avg top-1 score | Before {baseline.get('avg_top_score', 0)} | After {after.get('avg_top_score', 0)} |",
        "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report written: {REPORT_PATH}")


def main():
    from query import ensure_embeddings_table, get_conn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="RAG thread chunking — analyze or fix stored embeddings")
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
            print(json.dumps(run_retrieval_benchmark("current"), indent=2))
            return

        before_analysis = analyze_stored_chunks(conn)

        if args.analyze and not args.fix:
            out = {}
            for k, v in before_analysis.items():
                if k != "threads_detail":
                    out[k] = v
            print(json.dumps(out, indent=2))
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
            fix_stats = fix_oversized_chunks(conn, dry_run=args.dry_run, analysis=before_analysis)
            print(json.dumps(fix_stats, indent=2, default=str))

        if args.verify and args.fix and not args.dry_run:
            after = run_retrieval_benchmark("after")
            AFTER_PATH.write_text(json.dumps(after, indent=2, default=str), encoding="utf-8")
            after_db = post_fix_stats(conn)
            write_optimization_report(before_analysis, fix_stats, baseline or {}, after, after_db)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
