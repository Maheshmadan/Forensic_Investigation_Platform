
import logging
import math
import re
from collections import defaultdict
from datetime import datetime

import pandas as pd

from triage_db import db_cursor, ensure_triage_table, get_connection, load_config
from triage.effective_body import load_participant_fields_lookup

log = logging.getLogger(__name__)


def _parse_date(val):
    if val is None:
        return None
    try:
        ts = pd.to_datetime(val, utc=True)
        if pd.isna(ts):
            return None
        return ts.to_pydatetime()
    except Exception:
        return None


def _to_utc_naive(dt):
    if dt.tzinfo is not None:
        return dt.replace(tzinfo=None)
    return dt


def _keyword_pattern(keyword):
    k = keyword.strip().lower()
    if not k:
        return None
    if " " in k:
        return re.compile(re.escape(k), re.IGNORECASE)
    return re.compile(r"\b" + re.escape(k) + r"\b", re.IGNORECASE)


def keyword_score(text, keywords, min_len):
    """Word-boundary / phrase matching only (avoids SPE-in-respect false positives)."""
    if not text or not keywords:
        return 0.0
    words = re.findall(r"\b\w+\b", text.lower())
    word_count = max(len(words), 1)
    hits = 0
    for kw in keywords:
        if len(kw.strip()) < min_len:
            continue
        pat = _keyword_pattern(kw)
        if pat is None:
            continue
        hits = hits + len(pat.findall(text))
    if hits == 0:
        return 0.0
    density = hits / word_count
    return min(1.0, math.sqrt(density * 50))


def key_person_flag(participant, key_persons):
    if not key_persons:
        return 0
    hay = " ".join(
        [
            participant.get("from_email", ""),
            participant.get("to_email", ""),
            participant.get("sender_name", ""),
            participant.get("receiver_names", ""),
        ]
    ).lower()
    for person in key_persons:
        p = person.strip().lower()
        if p and p in hay:
            return 1
    return 0


def time_proximity_score(msg_date, start, end, sigma_days):
    if msg_date is None:
        return 0.0
    msg_date = _to_utc_naive(msg_date)
    start_n = _to_utc_naive(start)
    end_n = _to_utc_naive(end)
    mid = start_n + (end_n - start_n) / 2
    delta_days = abs((msg_date - mid).total_seconds()) / 86400.0
    if sigma_days <= 0:
        return 0.0
    return float(math.exp(-0.5 * (delta_days / sigma_days) ** 2))


def build_sender_daily_counts(rows):
    """sender_id -> date_str -> count"""
    counts = defaultdict(lambda: defaultdict(int))
    for r in rows:
        sid = r.get("sender_id")
        dt = _parse_date(r.get("date_utc"))
        if sid is None or dt is None:
            continue
        day = dt.strftime("%Y-%m-%d")
        counts[int(sid)][day] += 1
    return counts


def frequency_anomaly_score(
    sender_id,
    msg_date,
    daily_counts,
    z_cap,
    min_baseline_emails=5,
    min_active_days=7,
):
    if sender_id is None or msg_date is None:
        return 0.0

    by_day = daily_counts.get(int(sender_id), {})
    sender_history = sum(by_day.values())

    if sender_history < min_baseline_emails:
        log.debug(
            "frequency_anomaly=0 sender_id=%s: only %d emails (min baseline %d)",
            sender_id,
            sender_history,
            min_baseline_emails,
        )
        return 0.0

    if len(by_day) < max(2, min_active_days):
        log.debug(
            "frequency_anomaly=0 sender_id=%s: only %d active days (min %d)",
            sender_id,
            len(by_day),
            min_active_days,
        )
        return 0.0

    day = msg_date.strftime("%Y-%m-%d")
    daily_count = by_day.get(day, 0)

    if daily_count == 0:
        return 0.0

    if daily_count <= 1:
        return 0.0

    values = list(by_day.values())
    baseline_daily_avg = sum(values) / len(values)

    if baseline_daily_avg <= 0:
        return 0.0

    var = 0.0
    for v in values:
        var = var + (v - baseline_daily_avg) ** 2
    var = var / len(values)
    std = math.sqrt(var)

    if std < 1e-6:
        log.debug(
            "frequency_anomaly=0 sender_id=%s: zero variance baseline (mean=%.2f)",
            sender_id,
            baseline_daily_avg,
        )
        return 0.0

    z = (daily_count - baseline_daily_avg) / std
    if z <= 0:
        return 0.0
    return min(1.0, z / z_cap)


def combine_priority(scores, method, weights):
    ks = scores.get("keyword_score", 0.0)
    kp = float(scores.get("key_person_flag", 0))
    tp = scores.get("time_proximity_score", 0.0)
    fa = scores.get("frequency_anomaly_score", 0.0)

    if method == "geometric_mean":
        parts = [max(ks, 1e-6), max(kp, 1e-6) if kp else 1e-6, max(tp, 1e-6), max(fa, 1e-6)]
        log_sum = 0.0
        for p in parts:
            log_sum = log_sum + math.log(p)
        return float(math.exp(log_sum / len(parts)))

    w = weights
    total_w = sum(w.values()) or 1.0
    return (
        w.get("keyword_score", 0.25) * ks
        + w.get("key_person_flag", 0.25) * kp
        + w.get("time_proximity_score", 0.25) * tp
        + w.get("frequency_anomaly_score", 0.25) * fa
    ) / total_w


def fetch_triage_batch(conn, message_ids=None):
    sql = """
        SELECT t.message_id, t.thread_id, t.effective_body,
               m.date_utc, m.sender_id
        FROM triage t
        JOIN messages m ON m.message_id = t.message_id_int
    """
    params = ()
    if message_ids:
        sql += " WHERE t.message_id = ANY(%s)"
        params = (message_ids,)
    with db_cursor(conn) as cur:
        cur.execute(sql, params)
        rows = []
        for r in cur.fetchall():
            rows.append(dict(r))
        return rows


def run_prioritisation(
    conn,
    cfg=None,
    message_ids=None,
    participant_lookup=None,
):
    if cfg is None:
        cfg = load_config()
    ensure_triage_table(conn)
    if participant_lookup is None:
        participant_lookup = load_participant_fields_lookup(cfg)

    keywords = cfg.get("allegation_keywords", [])
    key_persons = cfg.get("key_persons", [])
    min_len = int(cfg.get("keyword_min_length", 3))
    sigma = float(cfg.get("time_decay_sigma_days", 90))
    z_cap = float(cfg.get("frequency_zscore_cap", 3.0))
    min_baseline = int(cfg.get("min_baseline_emails", 5))
    min_active_days = int(cfg.get("min_active_days_for_frequency", 7))
    freq_min_words = int(cfg.get("frequency_min_body_words", 15))
    method = cfg.get("priority_combine_method", "weighted_sum")
    weights = cfg.get("priority_weights", {})

    start = _parse_date(cfg.get("incident_date_start"))
    end = _parse_date(cfg.get("incident_date_end"))
    if not start or not end:
        raise ValueError("incident_date_start and incident_date_end required in config")

    rows = fetch_triage_batch(conn, message_ids)
    if not rows:
        return 0

    with db_cursor(conn) as cur:
        cur.execute(
            """
            SELECT message_id, sender_id, date_utc
            FROM messages
            """
        )
        all_msgs = []
        for r in cur.fetchall():
            all_msgs.append(dict(r))
    daily_counts = build_sender_daily_counts(all_msgs)

    updates = []
    for r in rows:
        mid = r["message_id"]
        body = r.get("effective_body") or ""
        part = participant_lookup.get(mid, {})
        subject = part.get("subject") or ""
        if subject:
            text_for_keywords = f"{subject}\n{body}".strip()
        else:
            text_for_keywords = body
        ks = keyword_score(text_for_keywords, keywords, min_len)
        kp = key_person_flag(participant_lookup.get(mid, {}), key_persons)
        dt = _parse_date(r.get("date_utc"))
        tp = time_proximity_score(dt, start, end, sigma)
        body_words = len(re.findall(r"\b\w+\b", body))
        if body_words < freq_min_words:
            fa = 0.0
        else:
            fa = frequency_anomaly_score(
                r.get("sender_id"),
                dt,
                daily_counts,
                z_cap,
                min_baseline_emails=min_baseline,
                min_active_days=min_active_days,
            )
        scores = {
            "keyword_score": ks,
            "key_person_flag": kp,
            "time_proximity_score": tp,
            "frequency_anomaly_score": fa,
        }
        priority = combine_priority(scores, method, weights)
        updates.append((ks, kp, tp, fa, priority, mid))

    with conn.cursor() as cur:
        cur.executemany(
            """
            UPDATE triage SET
                keyword_score = %s,
                key_person_flag = %s,
                time_proximity_score = %s,
                frequency_anomaly_score = %s,
                priority_score = %s
            WHERE message_id = %s AND priority_score IS NULL
            """,
            updates,
        )
    conn.commit()
    return len(updates)


def main(message_ids=None):
    conn = get_connection()
    try:
        return run_prioritisation(conn, message_ids=message_ids)
    finally:
        conn.close()


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=None, help="Process first N triage rows only")
    args = p.parse_args()
    ids = None
    if args.limit:
        conn = get_connection()
        with db_cursor(conn) as cur:
            cur.execute("SELECT message_id FROM triage ORDER BY message_id LIMIT %s", (args.limit,))
            ids = []
            for r in cur.fetchall():
                ids.append(r["message_id"])
        conn.close()
    n = main(ids)
    print(f"Prioritised {n} messages")
