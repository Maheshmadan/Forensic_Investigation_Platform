from __future__ import annotations

import argparse
import json
import logging
import os
import re
from pathlib import Path
from typing import Any

import psycopg2
import psycopg2.extras

from llm import generate_answer
from query import EMBEDDING_MODEL_NAME, get_conn

log = logging.getLogger("rag")

VECTOR_TOP_K = 20
KEYWORD_TOP_K = 20
BM25_TOP_K = 20
FINAL_TOP_K = 10
MIN_SCORE = 0.05  # soft floor only; never drop all results when chunks exist

_MODEL: Any = None


def _get_model():
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    try:
        from sentence_transformers import SentenceTransformer

        _MODEL = SentenceTransformer(EMBEDDING_MODEL_NAME)
        return _MODEL
    except Exception as e:
        log.warning("[RAG] SentenceTransformer unavailable: %s", e)
        return None


def _query_terms(query: str) -> list[str]:
    terms = [t for t in re.findall(r"[a-z0-9]+", query.lower()) if len(t) > 2]
    return terms[:12] or [query.lower()[:40]]


def _chunk_key(row: dict) -> tuple:
    return (row.get("thread_id"), row.get("chunk_index"), row.get("embedding_id"))


def vector_search(conn, query_vec, top_k: int = VECTOR_TOP_K) -> list[dict]:
    vec_str = str(query_vec.tolist())
    sql = """
        SELECT
            embedding_id,
            thread_id,
            chunk_index,
            message_ids_in_chunk,
            chunk_text,
            token_count,
            1 - (embedding <=> %s::vector) AS similarity_score
        FROM embeddings
        WHERE embedding IS NOT NULL
        ORDER BY embedding <=> %s::vector
        LIMIT %s;
    """
    try:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(sql, (vec_str, vec_str, top_k))
            rows = [dict(r) for r in cur.fetchall()]
    except Exception as e:
        conn.rollback()
        log.warning("[RAG] Vector search failed: %s", e)
        return []
    for r in rows:
        r["similarity_score"] = float(r.get("similarity_score") or 0)
        r["retrieval_source"] = "vector"
    return rows


def bm25_search(conn, query: str, top_k: int = BM25_TOP_K) -> list[dict]:
    terms = _query_terms(query)
    if not terms:
        return []

    score_parts = " + ".join(
        f"(CASE WHEN LOWER(chunk_text) LIKE %s THEN 1 ELSE 0 END)" for _ in terms
    )
    params: list[Any] = [f"%{t}%" for t in terms]
    params.append(top_k)

    sql = f"""
        SELECT
            embedding_id,
            thread_id,
            chunk_index,
            message_ids_in_chunk,
            chunk_text,
            token_count,
            ({score_parts})::float / {len(terms)} AS similarity_score
        FROM embeddings
        WHERE {' OR '.join('LOWER(chunk_text) LIKE %s' for _ in terms)}
        ORDER BY similarity_score DESC, thread_id, chunk_index
        LIMIT %s
    """
    like_params = [f"%{t}%" for t in terms]
    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute(sql, like_params + like_params + [top_k])
        rows = [dict(r) for r in cur.fetchall()]

    for r in rows:
        r["similarity_score"] = float(r.get("similarity_score") or 0)
        r["retrieval_source"] = "bm25"
    return rows


def _sender_match_sql() -> str:
    """SQL fragment: match sender display name or email on message_table."""
    return """(
        LOWER(COALESCE(sender_name, '')) LIKE %s
        OR LOWER(COALESCE(from_email, '')) LIKE %s
    )"""


def _message_rows_to_chunks(rows: list[dict], *, retrieval_source: str = "keyword") -> list[dict]:
    chunks: list[dict] = []
    for i, r in enumerate(rows):
        body = str(r.get("body") or r.get("email_subject") or r.get("clean_body") or "")
        score = max(0.15, 0.85 - i * 0.03)
        chunks.append({
            "embedding_id": None,
            "thread_id": r.get("thread_id"),
            "chunk_index": 0,
            "message_ids_in_chunk": [r.get("message_id")],
            "chunk_text": body[:4000],
            "token_count": len(body.split()),
            "similarity_score": score,
            "retrieval_source": retrieval_source,
            "_message_row": r,
        })
    return chunks


def sender_message_search(conn, sender: str, top_k: int = KEYWORD_TOP_K) -> list[dict]:
    """Search messages by sender display name or email (partial match)."""
    sender = (sender or "").strip()
    if not sender:
        return []

    pattern = f"%{sender.lower()}%"
    sender_params = [pattern, pattern]
    rows: list[dict] = []

    sql_mt = f"""
        SELECT message_id, thread_id,
               from_email AS email_sender, subject AS email_subject,
               date_utc AS email_date, clean_body AS body,
               sender_name, receiver_names AS receiver_name,
               folder_path AS folder, source
        FROM message_table
        WHERE {_sender_match_sql()}
        ORDER BY date_utc DESC NULLS LAST
        LIMIT %s
    """
    try:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(sql_mt, sender_params + [top_k])
            rows.extend(dict(r) for r in cur.fetchall())
    except Exception as e:
        log.warning("[RAG] sender search on message_table failed: %s", e)

    remaining = max(0, top_k - len(rows))
    if remaining:
        sql_msgs = f"""
            SELECT
                CAST(m.message_id AS TEXT) AS message_id,
                CAST(m.thread_id AS TEXT) AS thread_id,
                COALESCE(sp.email_address, sp.normalized_email) AS email_sender,
                COALESCE(m.subject, t.subject) AS email_subject,
                m.date_utc AS email_date,
                COALESCE(m.effective_body, m.clean_body) AS body,
                COALESCE(sp.display_name, 'Unknown') AS sender_name,
                NULL AS receiver_name,
                'messages' AS folder,
                m.source
            FROM messages m
            LEFT JOIN participants sp ON m.sender_id = sp.participant_id
            LEFT JOIN threads t ON m.thread_id = t.thread_id
            WHERE (
                LOWER(COALESCE(sp.display_name, '')) LIKE %s
                OR LOWER(COALESCE(sp.email_address, '')) LIKE %s
                OR LOWER(COALESCE(sp.normalized_email, '')) LIKE %s
            )
            ORDER BY m.date_utc DESC NULLS LAST
            LIMIT %s
        """
        try:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(sql_msgs, sender_params + [remaining])
                rows.extend(dict(r) for r in cur.fetchall())
        except Exception as e:
            log.warning("[RAG] sender search on messages failed: %s", e)

    seen: set[str] = set()
    deduped: list[dict] = []
    for r in rows:
        mid = str(r.get("message_id") or "")
        if mid and mid not in seen:
            seen.add(mid)
            deduped.append(r)
    return _message_rows_to_chunks(deduped[:top_k], retrieval_source="sender")


def keyword_message_search(
    conn,
    query: str,
    top_k: int = KEYWORD_TOP_K,
    *,
    sender: str | None = None,
) -> list[dict]:
    """Keyword search on message_table; optional sender filter (name or email)."""
    terms = _query_terms(query)
    if not terms and not (sender or "").strip():
        return []

    params: list[Any] = []
    clauses: list[str] = []

    if terms:
        text_where = " OR ".join(
            ["(LOWER(COALESCE(clean_body,'')) LIKE %s OR LOWER(COALESCE(subject,'')) LIKE %s)"
             for _ in terms]
        )
        clauses.append(f"({text_where})")
        for t in terms:
            params.extend([f"%{t}%", f"%{t}%"])

    if (sender or "").strip():
        clauses.append(_sender_match_sql())
        pat = f"%{sender.strip().lower()}%"
        params.extend([pat, pat])

    if not clauses:
        return []

    where = " AND ".join(clauses)
    params.append(top_k)

    sql = f"""
        SELECT message_id, thread_id,
               from_email AS email_sender, subject AS email_subject,
               date_utc AS email_date, clean_body AS body,
               sender_name, receiver_names AS receiver_name,
               folder_path AS folder
        FROM message_table
        WHERE {where}
        ORDER BY date_utc DESC NULLS LAST
        LIMIT %s
    """
    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute(sql, params)
        rows = [dict(r) for r in cur.fetchall()]

    return _message_rows_to_chunks(rows, retrieval_source="keyword")


def rerank_hybrid(vector_hits: list[dict], bm25_hits: list[dict], keyword_hits: list[dict]) -> list[dict]:
    """Merge vector, BM25, and keyword hits with reciprocal-rank fusion."""
    fused: dict[tuple, dict] = {}
    weights = {"vector": 1.0, "bm25": 0.85, "keyword": 0.7}

    for source, hits in (("vector", vector_hits), ("bm25", bm25_hits), ("keyword", keyword_hits)):
        w = weights[source]
        for rank, row in enumerate(hits, start=1):
            key = _chunk_key(row)
            rrf = w / (60 + rank)
            if key not in fused:
                merged = dict(row)
                merged["similarity_score"] = float(row.get("similarity_score") or 0)
                merged["rrf_score"] = rrf
                merged["sources"] = {source}
                fused[key] = merged
            else:
                fused[key]["rrf_score"] = fused[key].get("rrf_score", 0) + rrf
                fused[key]["sources"] = fused[key].get("sources", set()) | {source}
                fused[key]["similarity_score"] = max(
                    fused[key]["similarity_score"],
                    float(row.get("similarity_score") or 0),
                )

    ranked = sorted(
        fused.values(),
        key=lambda x: (x.get("rrf_score", 0), x.get("similarity_score", 0)),
        reverse=True,
    )
    return ranked[:FINAL_TOP_K]


def _safe_rollback(conn) -> None:
    try:
        conn.rollback()
    except Exception:
        pass


def _attachment_table_ready(conn) -> bool:
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT 1 FROM information_schema.tables
                WHERE table_schema = 'public' AND table_name = 'attachment_table'
                """
            )
            if cur.fetchone() is None:
                return False
            cur.execute(
                """
                SELECT 1 FROM information_schema.columns
                WHERE table_schema = 'public' AND table_name = 'attachment_table'
                  AND column_name = 'message_id_int'
                """
            )
            return cur.fetchone() is not None
    except Exception:
        _safe_rollback(conn)
        return False


def fetch_attachments_for_messages(conn, message_ids):
    if not message_ids or not _attachment_table_ready(conn):
        return {}
    int_ids = []
    for mid in message_ids:
        if isinstance(mid, int):
            int_ids.append(mid)
        else:
            m = re.search(r"(\d+)$", str(mid))
            if m:
                int_ids.append(int(m.group(1)))
    if not int_ids:
        return {}

    sql = """
        SELECT message_id_int, attachment_id, attachment_name, pdf_filename, pdf_path
        FROM attachment_table
        WHERE message_id_int = ANY(%s)
    """
    try:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(sql, (int_ids,))
            rows = [dict(r) for r in cur.fetchall()]
    except Exception as exc:
        log.debug("[RAG] attachment lookup skipped: %s", exc)
        _safe_rollback(conn)
        return {}

    by_mid: dict[int, list] = {}
    for r in rows:
        mid = r.get("message_id_int")
        if mid is None:
            continue
        by_mid.setdefault(int(mid), []).append(r)
    return by_mid


def _normalize_msg_id(val) -> str | int | None:
    if val is None:
        return None
    if isinstance(val, int):
        return val
    s = str(val).strip()
    if s.isdigit():
        return int(s)
    return s


def fetch_message_details(conn, message_ids):
    if not message_ids:
        return []

    norm_ids = [_normalize_msg_id(m) for m in message_ids]
    norm_ids = [m for m in norm_ids if m is not None]
    if not norm_ids:
        return []

    int_ids = [m for m in norm_ids if isinstance(m, int)]
    str_ids = [m for m in norm_ids if isinstance(m, str)]

    results: list[dict] = []

    if int_ids:
        sql = """
            SELECT
                m.message_id,
                m.thread_id,
                m.date_utc,
                m.effective_body,
                m.clean_body,
                m.body_source,
                m.source_message_id,
                COALESCE(sp.display_name, 'Unknown') AS sender_name,
                COALESCE(sp.email_address, sp.normalized_email, 'unknown') AS sender_email,
                COALESCE(t.subject, m.subject, '(no subject)') AS thread_subject,
                COALESCE(rn.names, 'Unknown') AS receiver_names,
                COALESCE(re.emails, 'unknown') AS receiver_emails,
                'messages' AS source_table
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
            WHERE m.message_id = ANY(%s)
        """
        try:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(sql, (int_ids,))
                results.extend(dict(r) for r in cur.fetchall())
        except Exception as exc:
            log.warning("[RAG] messages lookup failed: %s", exc)
            _safe_rollback(conn)

    if str_ids:
        sql = """
            SELECT
                message_id,
                thread_id,
                date_utc,
                clean_body AS effective_body,
                clean_body,
                'message_table' AS body_source,
                source_message_id,
                COALESCE(sender_name, from_email, 'Unknown') AS sender_name,
                COALESCE(from_email, 'unknown') AS sender_email,
                COALESCE(subject, '(no subject)') AS thread_subject,
                COALESCE(receiver_names, to_email, 'Unknown') AS receiver_names,
                COALESCE(to_email, 'unknown') AS receiver_emails,
                COALESCE(folder_path, source, 'message_table') AS source_table
            FROM message_table
            WHERE message_id = ANY(%s)
               OR source_message_id = ANY(%s)
        """
        try:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(sql, (str_ids, str_ids))
                results.extend(dict(r) for r in cur.fetchall())
        except Exception as exc:
            log.warning("[RAG] message_table lookup failed: %s", exc)
            _safe_rollback(conn)

    return results


def snippet(body, n=240):
    if not body:
        return ""
    s = str(body).strip().replace("\n", " ")
    return s if len(s) <= n else s[: n - 3] + "..."


def pick_display_body(msg):
    clean = msg.get("clean_body")
    if clean and len(str(clean).strip()) > 30:
        return str(clean).strip()
    return str(msg.get("effective_body") or "").strip()


def build_evidence(chunks, conn):
    evidence = []
    seen = set()

    for ch in chunks:
        score = float(ch.get("similarity_score") or ch.get("rrf_score") or 0)
        chunk_text = ch.get("chunk_text") or ""
        chunk_index = ch.get("chunk_index")
        thread_id = ch.get("thread_id")
        msg_ids = ch.get("message_ids_in_chunk") or []

        if ch.get("_message_row"):
            msg = dict(ch["_message_row"])
            msg["source_table"] = msg.get("folder") or "message_table"
            messages = [msg]
        else:
            messages = fetch_message_details(conn, msg_ids)

        att_by_mid = fetch_attachments_for_messages(conn, msg_ids)
        for msg in messages:
            mid = msg.get("message_id")
            if mid in seen:
                continue
            seen.add(mid)

            body = pick_display_body(msg)
            dt = msg.get("date_utc") or msg.get("email_date")
            sent = dt.strftime("%Y-%m-%d %H:%M:%S") if dt is not None and hasattr(dt, "strftime") else str(dt or "")

            int_mid = mid if isinstance(mid, int) else None
            if int_mid is None:
                m = re.search(r"(\d+)$", str(mid))
                int_mid = int(m.group(1)) if m else None

            atts = att_by_mid.get(int_mid, []) if int_mid else []
            att_citations = []
            source_file = msg.get("source_table") or "message_table"
            for a in atts:
                path = a.get("pdf_path") or ""
                att_citations.append({
                    "attachment_id": a.get("attachment_id"),
                    "attachment_name": a.get("attachment_name"),
                    "pdf_filename": a.get("pdf_filename"),
                    "pdf_path": path if path and Path(path).is_file() else None,
                })
                if a.get("pdf_filename"):
                    source_file = a.get("pdf_filename")

            participant = msg.get("sender_email") or msg.get("email_sender") or msg.get("sender_name") or "unknown"
            chunk_id = f"chunk_{thread_id}_{chunk_index}"

            evidence.append({
                "message_id": mid,
                "sender": msg.get("sender_name") or "Unknown",
                "sender_email": msg.get("sender_email") or msg.get("email_sender") or "unknown",
                "receiver": msg.get("receiver_names") or msg.get("receiver_name") or "Unknown",
                "receiver_email": msg.get("receiver_emails") or msg.get("email_to") or "unknown",
                "sent_date": sent,
                "thread_id": thread_id,
                "thread_subject": msg.get("thread_subject") or msg.get("email_subject") or "(no subject)",
                "chunk_index": chunk_index,
                "chunk_id": chunk_id,
                "chunk_text": chunk_text,
                "snippet": snippet(body or chunk_text),
                "relevance_score": round(score, 4),
                "participant": participant,
                "source_file": source_file,
                "attachments": att_citations,
            })

    evidence.sort(key=lambda x: x["relevance_score"], reverse=True)
    return evidence


def fallback_summary(evidence):
    if not evidence:
        return "No matching messages found for this query."
    lines = ["Top relevant messages:"]
    for i, ev in enumerate(evidence[:5], 1):
        mid = ev.get("message_id")
        sender = ev.get("sender", "Unknown")
        d = str(ev.get("sent_date", ""))[:10]
        lines.append(
            f"{i}. [{mid}, {sender}, {d}] score={ev.get('relevance_score')} - {ev.get('snippet', '')}"
        )
    return "\n".join(lines)


def count_searched(conn):
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM message_table")
        msg_table_count = cur.fetchone()[0]
        try:
            cur.execute("SELECT COUNT(*) FROM messages WHERE effective_body IS NOT NULL")
            msg_count = cur.fetchone()[0]
        except Exception:
            msg_count = msg_table_count
        cur.execute("SELECT COUNT(*) FROM embeddings")
        emb_count = cur.fetchone()[0]
        cur.execute("SELECT COUNT(DISTINCT thread_id) FROM embeddings")
        thread_count = cur.fetchone()[0]
    return max(int(msg_count), int(msg_table_count)), int(thread_count), int(emb_count)


def _format_chunk_row(ch: dict) -> dict:
    sources = ch.get("sources")
    if isinstance(sources, set):
        source = ",".join(sorted(sources))
    else:
        source = ch.get("retrieval_source") or ""
    return {
        "embedding_id": ch.get("embedding_id"),
        "thread_id": ch.get("thread_id"),
        "chunk_index": ch.get("chunk_index"),
        "message_ids_in_chunk": list(ch.get("message_ids_in_chunk") or []),
        "chunk_text": ch.get("chunk_text") or "",
        "token_count": ch.get("token_count"),
        "similarity_score": round(float(ch.get("similarity_score") or ch.get("rrf_score") or 0), 4),
        "retrieval_source": source,
    }


def retrieve_chunks(
    query: str,
    *,
    sender: str | None = None,
    top_k: int = FINAL_TOP_K,
) -> dict[str, Any]:
    """
    Hybrid RAG retrieval over embeddings (vector + BM25 + keyword).
    Returns raw chunk rows — no message_table expansion, no LLM answer.
    """
    query_text = (query or "").strip()
    sender_text = (sender or "").strip()
    if not query_text:
        raise ValueError("query is required")

    if sender_text:
        search_mode = "hybrid_query_and_sender" if query_text else "sender_filter"
    else:
        search_mode = "hybrid"

    conn = get_conn()
    try:
        from database import pgvector_enabled

        has_pgvector = pgvector_enabled(conn)
        messages_searched, threads_searched, embedding_rows = count_searched(conn)

        vector_hits: list[dict] = []
        model = _get_model()
        if has_pgvector and model is not None and embedding_rows > 0:
            try:
                qvec = model.encode(query_text)
                vector_hits = vector_search(conn, qvec, top_k=VECTOR_TOP_K)
            except Exception as e:
                conn.rollback()
                log.warning("[RAG] Vector search failed: %s", e)

        bm25_hits = (
            bm25_search(conn, query_text, top_k=BM25_TOP_K) if embedding_rows > 0 else []
        )

        if sender_text:
            keyword_hits = keyword_message_search(
                conn, query_text, top_k=KEYWORD_TOP_K, sender=sender_text
            )
        else:
            keyword_hits = keyword_message_search(conn, query_text, top_k=KEYWORD_TOP_K)

        ranked = rerank_hybrid(vector_hits, bm25_hits, keyword_hits)[:top_k]
        chunks = [_format_chunk_row(ch) for ch in ranked]

        return {
            "query": query_text,
            "sender": sender_text or None,
            "search_mode": search_mode,
            "chunks": chunks,
            "chunk_count": len(chunks),
            "messages_searched": messages_searched,
            "threads_searched": threads_searched,
            "embedding_rows": embedding_rows,
            "retrieval_stats": {
                "vector_hits": len(vector_hits),
                "bm25_hits": len(bm25_hits),
                "keyword_hits": len(keyword_hits),
                "reranked_hits": len(ranked),
            },
        }
    finally:
        conn.close()


def answer_query(
    query: str | None = None,
    *,
    sender: str | None = None,
    use_llm=True,
    top_k: int = FINAL_TOP_K,
):
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from observability.mlflow_manager import get_manager
    from observability.tracing import merge_stage_metrics

    mgr = get_manager()
    outer = (
        mgr.stage("rag_query", run_type="rag", params={"query": (query or "")[:200], "sender": sender or ""})
        if not mgr._has_active_run()
        else _null_context()
    )
    with outer:
        result = _answer_query_impl(query, sender=sender, use_llm=use_llm, top_k=top_k, mgr=mgr)
    obs = result.pop("observability", {})
    merge_stage_metrics({k: float(v) for k, v in obs.items() if isinstance(v, (int, float))})
    return result


class _null_context:
    def __enter__(self):
        return {}

    def __exit__(self, *args):
        return False


def _answer_query_impl(
    query: str | None,
    *,
    sender: str | None,
    use_llm: bool,
    top_k: int,
    mgr,
):
    obs: dict[str, float] = {}
    query_text = (query or "").strip()
    sender_text = (sender or "").strip()

    with mgr.stage("query_received", run_type="rag"):
        pass

    with mgr.stage("query_preprocessing", run_type="rag"):
        semantic_q = query_text or (f"email messages from {sender_text}" if sender_text else "")
        if sender_text and query_text:
            search_mode = "hybrid_query_and_sender"
        elif sender_text:
            search_mode = "sender"
        else:
            search_mode = "hybrid"

    log.info("[RAG] query=%r sender=%r mode=%s", query_text, sender_text, search_mode)
    conn = get_conn()
    llm_mode = os.getenv("RAG_LLM_MODE", "none")

    try:
        from database import pgvector_enabled

        has_pgvector = pgvector_enabled(conn)
        if not has_pgvector:
            log.warning(
                "[RAG] pgvector extension missing — vector search disabled. "
                "Connect to forensic_data and run: CREATE EXTENSION vector; "
                "(requires pgvector installed on PostgreSQL, or use docker compose postgres)."
            )

        messages_searched, threads_searched, embedding_rows = count_searched(conn)

        vector_hits: list[dict] = []
        with mgr.stage("query_embedding_generation", run_type="rag") as m:
            model = _get_model()
            if has_pgvector and model is not None and embedding_rows > 0 and semantic_q:
                try:
                    qvec = model.encode(semantic_q)
                    obs["query_embedding_time"] = float(m.get("duration_sec", 0))
                    with mgr.stage("vector_search", run_type="rag") as vs:
                        vector_hits = vector_search(conn, qvec, top_k=VECTOR_TOP_K)
                        obs["retrieval_time"] = obs.get("retrieval_time", 0) + float(vs.get("duration_sec", 0))
                except Exception as e:
                    conn.rollback()
                    log.warning("[RAG] Vector search failed: %s", e)

        with mgr.stage("bm25_search", run_type="rag") as m:
            bm25_hits = bm25_search(conn, semantic_q, top_k=BM25_TOP_K) if embedding_rows > 0 and semantic_q else []
            obs["retrieval_time"] = obs.get("retrieval_time", 0) + float(m.get("duration_sec", 0))

        with mgr.stage("chunk_retrieval", run_type="rag") as m:
            if query_text and sender_text:
                keyword_hits = keyword_message_search(
                    conn, query_text, top_k=KEYWORD_TOP_K, sender=sender_text
                )
            elif query_text:
                keyword_hits = keyword_message_search(conn, query_text, top_k=KEYWORD_TOP_K)
            elif sender_text:
                keyword_hits = sender_message_search(conn, sender_text, top_k=KEYWORD_TOP_K)
            else:
                keyword_hits = []
            obs["chunks_retrieved"] = float(
                len(vector_hits) + len(bm25_hits) + len(keyword_hits)
            )

        log.info("[RAG] Vector results: %d", len(vector_hits))
        log.info("[RAG] BM25 results: %d", len(bm25_hits))
        log.info("[RAG] Keyword/sender results: %d", len(keyword_hits))

        with mgr.stage("reranking", run_type="rag") as m:
            chunks = rerank_hybrid(vector_hits, bm25_hits, keyword_hits)
            obs["reranking_time"] = float(m.get("duration_sec", 0))
        log.info("[RAG] Reranked results: %d", len(chunks))

        if not chunks:
            obs["total_rag_time"] = sum(obs.values())
            return {
                "query": query_text or None,
                "sender": sender_text or None,
                "answer_summary": "No matching messages found for this search.",
                "retrieved_chunks": [],
                "evidence": [],
                "citations": [],
                "messages_searched": messages_searched,
                "threads_searched": threads_searched,
                "search_mode": f"{search_mode}_empty",
                "observability": obs,
            }

        chunks = chunks[:top_k]
        log.info("[RAG] Final chunks: %d", len(chunks))

        with mgr.stage("context_assembly", run_type="rag") as m:
            evidence = build_evidence(chunks, conn)
            obs["context_build_time"] = float(m.get("duration_sec", 0))
            obs["chunks_used"] = float(len(evidence))

        retrieved_chunks = [
            {
                "message_id": ev.get("message_id"),
                "thread_id": ev.get("thread_id"),
                "score": ev.get("relevance_score"),
                "chunk_text": ev.get("chunk_text") or ev.get("snippet"),
                "chunk_id": ev.get("chunk_id"),
            }
            for ev in evidence[:top_k]
        ]

        citations = [
            {
                "message_id": ev.get("message_id"),
                "thread_id": ev.get("thread_id"),
                "participant": ev.get("participant") or ev.get("sender_email"),
                "source_file": ev.get("source_file"),
                "chunk_id": ev.get("chunk_id"),
                "score": ev.get("relevance_score"),
                "snippet": ev.get("snippet"),
            }
            for ev in evidence
        ]

        llm_prompt = query_text or f"Messages from sender: {sender_text}"
        summary = None
        if use_llm and llm_mode != "none" and evidence:
            with mgr.stage("prompt_construction", run_type="rag"):
                pass
            try:
                with mgr.stage("llm_inference", run_type="rag") as llm_m:
                    summary = generate_answer(llm_prompt, chunks, evidence, mode=llm_mode)
                    obs["llm_inference_time"] = float(llm_m.get("duration_sec", 0))
            except Exception as e:
                log.warning("[RAG] LLM answer failed: %s", e)

        with mgr.stage("response_formatting", run_type="rag") as m:
            if not summary:
                summary = fallback_summary(evidence)
            obs["response_format_time"] = float(m.get("duration_sec", 0))

        obs["total_rag_time"] = sum(v for k, v in obs.items() if k.endswith("_time") or k == "total_rag_time")

        return {
            "query": query_text or None,
            "sender": sender_text or None,
            "answer_summary": summary,
            "retrieved_chunks": retrieved_chunks,
            "evidence": evidence,
            "citations": citations,
            "messages_searched": messages_searched,
            "threads_searched": threads_searched,
            "search_mode": search_mode,
            "retrieval_stats": {
                "vector_hits": len(vector_hits),
                "bm25_hits": len(bm25_hits),
                "keyword_hits": len(keyword_hits),
                "reranked_hits": len(chunks),
                "final_chunks": len(retrieved_chunks),
            },
            "observability": obs,
        }
    finally:
        conn.close()


