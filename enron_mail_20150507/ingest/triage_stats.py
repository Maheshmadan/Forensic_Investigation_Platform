"""Triage statistics: global corpus vs one ingest upload."""

from utils.database import db_cursor, get_connection


def _label_sum(label_rows, *names):
    total = 0
    for name in names:
        total = total + label_rows.get(name, 0)
    return total


def compute_triage_stats(conn, message_ids=None):
    """
    Aggregate triage table.

    message_ids=None -> entire corpus (global).
    message_ids=[...] -> only that upload batch.
    """
    where = ""
    params = []
    if message_ids is not None:
        if not message_ids:
            return _empty_stats(scope="upload", message_ids=[])
        where = " WHERE message_id = ANY(%s)"
        params.append(message_ids)

    with db_cursor(conn) as cur:
        cur.execute("SELECT COUNT(*) AS n FROM triage" + where, params)
        total = int(cur.fetchone()["n"])

        cur.execute(
            """
            SELECT COALESCE(LOWER(triage_label), 'unlabeled') AS label, COUNT(*) AS cnt
            FROM triage"""
            + where
            + """
            GROUP BY 1
            """,
            params,
        )
        label_rows = {}
        for r in cur.fetchall():
            label_rows[r["label"]] = int(r["cnt"])

        dup_sql = "SELECT COUNT(*) AS n FROM triage" + where
        if where:
            dup_sql = dup_sql + " AND COALESCE(is_duplicate, FALSE) = TRUE"
        else:
            dup_sql = dup_sql + " WHERE COALESCE(is_duplicate, FALSE) = TRUE"
        cur.execute(dup_sql, params)
        duplicates = int(cur.fetchone()["n"])

        cur.execute(
            """
            SELECT
              COUNT(*) FILTER (WHERE priority_score >= 0.66) AS high,
              COUNT(*) FILTER (WHERE priority_score >= 0.33 AND priority_score < 0.66) AS medium,
              COUNT(*) FILTER (WHERE priority_score < 0.33) AS low,
              COUNT(*) FILTER (WHERE priority_score IS NULL) AS unscored
            FROM triage"""
            + where,
            params,
        )
        pr = cur.fetchone()
        priority_distribution = {
            "high": int(pr["high"] or 0),
            "medium": int(pr["medium"] or 0),
            "low": int(pr["low"] or 0),
            "unscored": int(pr["unscored"] or 0),
        }

        cur.execute(
            """
            SELECT
              COUNT(*) FILTER (WHERE processed_at IS NOT NULL) AS success,
              COUNT(*) FILTER (WHERE processed_at IS NULL) AS pending
            FROM triage"""
            + where,
            params,
        )
        proc = cur.fetchone()

        non_dup_where = where
        non_dup_params = list(params)
        if non_dup_where:
            non_dup_where = non_dup_where + " AND COALESCE(is_duplicate, FALSE) = FALSE"
        else:
            non_dup_where = " WHERE COALESCE(is_duplicate, FALSE) = FALSE"
        cur.execute("SELECT COUNT(*) AS n FROM triage" + non_dup_where, non_dup_params)
        non_duplicate_total = int(cur.fetchone()["n"])

    msg_id_count = None
    if message_ids is not None:
        msg_id_count = len(message_ids)

    return {
        "total_messages": total,
        "non_duplicate_messages": non_duplicate_total,
        "relevant": _label_sum(label_rows, "relevant"),
        "non_relevant": _label_sum(label_rows, "irrelevant", "non-relevant", "not relevant"),
        "needs_review": _label_sum(label_rows, "needs review", "for_review", "review"),
        "unlabeled": label_rows.get("unlabeled", 0),
        "duplicates_detected": duplicates,
        "priority_distribution": priority_distribution,
        "processing": {
            "success": int(proc["success"] or 0),
            "pending_or_failed": int(proc["pending"] or 0),
        },
        "label_breakdown": label_rows,
        "message_id_count": msg_id_count,
    }


def _empty_stats(scope="upload", message_ids=None):
    if message_ids is None:
        message_ids = []
    return {
        "scope": scope,
        "total_messages": 0,
        "non_duplicate_messages": 0,
        "relevant": 0,
        "non_relevant": 0,
        "needs_review": 0,
        "unlabeled": 0,
        "duplicates_detected": 0,
        "priority_distribution": {"high": 0, "medium": 0, "low": 0, "unscored": 0},
        "processing": {"success": 0, "pending_or_failed": 0},
        "label_breakdown": {},
        "message_id_count": len(message_ids),
    }


def global_triage_stats():
    conn = get_connection()
    try:
        data = compute_triage_stats(conn, message_ids=None)
        data["scope"] = "global"
        return data
    finally:
        conn.close()


def upload_triage_stats(run_id):
    from ingest.runs import get_ingest_run_meta, get_message_ids_for_run

    meta = get_ingest_run_meta(run_id)
    if meta is None:
        return {"found": False, "ingest_run_id": run_id}

    message_ids = get_message_ids_for_run(run_id)
    conn = get_connection()
    try:
        stats = compute_triage_stats(conn, message_ids=message_ids)
        in_triage = stats["total_messages"]
        not_yet = len(message_ids) - in_triage
        if not_yet < 0:
            not_yet = 0
        stats["scope"] = "upload"
        stats["found"] = True
        stats["ingest_run_id"] = run_id
        stats["ingest_started_at"] = meta.get("started_at")
        stats["ingest_stages"] = meta.get("stages")
        stats["upload_message_ids"] = len(message_ids)
        stats["triage_rows_for_upload"] = in_triage
        stats["not_yet_in_triage"] = not_yet
        return stats
    finally:
        conn.close()
