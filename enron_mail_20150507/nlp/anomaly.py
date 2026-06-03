"""Communication anomaly detection (volume spikes, new relationships, off-hours)."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd


def _table_exists(conn, name: str) -> bool:
    sql = """
        SELECT EXISTS (
            SELECT 1 FROM information_schema.tables
            WHERE table_schema = 'public' AND table_name = %s
        )
    """
    return bool(pd.read_sql(sql, conn, params=(name,)).iloc[0, 0])


def _z_to_confidence(z: float) -> float:
    return round(1.0 / (1.0 + math.exp(-(z - 2.0))), 3)


def detect_volume_spikes(conn, min_messages: int = 5, has_messages: bool = True) -> list[dict[str, Any]]:
    if has_messages:
        sql_daily = """
            SELECT DATE(date_utc) AS d, COUNT(*) AS cnt
            FROM messages
            WHERE date_utc IS NOT NULL
            GROUP BY 1 ORDER BY d
        """
    else:
        sql_daily = """
            SELECT LEFT(TRIM(email_date::text), 10) AS d, COUNT(*) AS cnt
            FROM message_table
            WHERE email_date IS NOT NULL AND TRIM(email_date::text) <> ''
            GROUP BY 1 ORDER BY d
        """
    df = pd.read_sql(sql_daily, conn)
    spikes: list[dict[str, Any]] = []
    if len(df) >= 7:
        rolling = df["cnt"].rolling(7, min_periods=3).mean()
        std = df["cnt"].rolling(7, min_periods=3).std().fillna(1)
        for i, row in df.iterrows():
            mu = rolling.iloc[i]
            if pd.isna(mu):
                continue
            z = (row["cnt"] - mu) / max(std.iloc[i], 1)
            if z >= 2.0 and row["cnt"] >= min_messages:
                spikes.append({
                    "type": "volume_spike",
                    "date": str(row["d"]),
                    "message_count": int(row["cnt"]),
                    "expected_avg": round(float(mu), 1),
                    "z_score": round(float(z), 2),
                    "confidence": _z_to_confidence(float(z)),
                    "evidence": {
                        "metric": "daily_message_count",
                        "observed": int(row["cnt"]),
                        "rolling_7d_mean": round(float(mu), 1),
                    },
                })
    spikes.sort(key=lambda s: s["z_score"], reverse=True)
    return spikes[:15]


def detect_new_relationships(conn, window_days: int = 30, min_interactions: int = 3,
                             limit: int = 15) -> list[dict[str, Any]]:
    if not (_table_exists(conn, "messages") and _table_exists(conn, "message_participants")):
        return []
    sql = """
        WITH dyads AS (
            SELECT m.sender_id AS a, mp.participant_id AS b,
                   MIN(m.date_utc) AS first_seen,
                   MAX(m.date_utc) AS last_seen,
                   COUNT(*) AS cnt
            FROM messages m
            JOIN message_participants mp
              ON mp.message_id = m.message_id AND mp.role = 'to'
            WHERE m.sender_id IS NOT NULL AND m.date_utc IS NOT NULL
              AND m.sender_id <> mp.participant_id
            GROUP BY 1, 2
        )
        SELECT d.a, d.b, d.first_seen, d.last_seen, d.cnt,
               pa.display_name AS a_name, pb.display_name AS b_name
        FROM dyads d
        LEFT JOIN participants pa ON d.a = pa.participant_id
        LEFT JOIN participants pb ON d.b = pb.participant_id
        WHERE d.first_seen >= (SELECT MAX(date_utc) - (%s || ' days')::interval FROM messages)
          AND d.cnt >= %s
        ORDER BY d.cnt DESC
        LIMIT %s
    """
    df = pd.read_sql(sql, conn, params=(str(window_days), min_interactions, limit))
    out: list[dict[str, Any]] = []
    max_cnt = float(df["cnt"].max()) if not df.empty else 1.0
    for _, r in df.iterrows():
        cnt = int(r["cnt"])
        confidence = round(min(0.99, 0.4 + 0.6 * (cnt / max_cnt)), 3)
        out.append({
            "type": "new_relationship",
            "from": r.get("a_name") or f"P{r['a']}",
            "to": r.get("b_name") or f"P{r['b']}",
            "interactions": cnt,
            "first_seen": str(r["first_seen"]),
            "last_seen": str(r["last_seen"]),
            "confidence": confidence,
            "evidence": {
                "from_participant_id": int(r["a"]),
                "to_participant_id": int(r["b"]),
                "window_days": window_days,
                "interaction_count": cnt,
            },
        })
    return out


def detect_behavioral_anomalies(conn, min_messages: int = 20, off_hours_ratio: float = 0.5,
                                limit: int = 15) -> list[dict[str, Any]]:
    if not _table_exists(conn, "messages"):
        return []
    sql = """
        SELECT m.sender_id,
               p.display_name,
               COUNT(*) AS total,
               COUNT(*) FILTER (
                   WHERE EXTRACT(HOUR FROM m.date_utc) < 6
                      OR EXTRACT(HOUR FROM m.date_utc) >= 22
               ) AS off_hours
        FROM messages m
        LEFT JOIN participants p ON m.sender_id = p.participant_id
        WHERE m.date_utc IS NOT NULL AND m.sender_id IS NOT NULL
        GROUP BY 1, 2
        HAVING COUNT(*) >= %s
    """
    df = pd.read_sql(sql, conn, params=(min_messages,))
    out: list[dict[str, Any]] = []
    for _, r in df.iterrows():
        total = int(r["total"])
        off = int(r["off_hours"])
        ratio = off / total if total else 0.0
        if ratio >= off_hours_ratio:
            out.append({
                "type": "behavioral_off_hours",
                "participant": r.get("display_name") or f"P{r['sender_id']}",
                "total_messages": total,
                "off_hours_messages": off,
                "off_hours_ratio": round(ratio, 3),
                "confidence": round(min(0.99, ratio), 3),
                "evidence": {
                    "participant_id": int(r["sender_id"]),
                    "off_hours_definition": "hour < 6 or hour >= 22 (UTC)",
                    "off_hours": off,
                    "total": total,
                },
            })
    out.sort(key=lambda s: s["off_hours_ratio"], reverse=True)
    return out[:limit]


def detect_communication_anomalies(
    conn,
    min_messages: int = 5,
    window_days: int = 30,
    behavioral_min_messages: int = 20,
) -> dict[str, Any]:
    has_messages = _table_exists(conn, "messages")
    volume_spikes = detect_volume_spikes(conn, min_messages=min_messages, has_messages=has_messages)
    new_relationships = detect_new_relationships(conn, window_days=window_days)
    behavioral = detect_behavioral_anomalies(conn, min_messages=behavioral_min_messages)

    return {
        "summary": {
            "volume_spikes": len(volume_spikes),
            "new_relationships": len(new_relationships),
            "behavioral_anomalies": len(behavioral),
        },
        "volume_spikes": volume_spikes,
        "new_relationships": new_relationships,
        "behavioral_anomalies": behavioral,
        "recent_high_volume_dyads": new_relationships,
        "source_table": "messages" if has_messages else "message_table",
        "parameters": {
            "min_messages": min_messages,
            "window_days": window_days,
            "behavioral_min_messages": behavioral_min_messages,
        },
        "assumptions": (
            "Volume: z-score on 7-day rolling daily counts. New relationships: "
            "sender->recipient dyads first seen within window_days of the latest "
            "message. Behavioral: senders with >=50% off-hours (UTC) messages."
        ),
    }
