
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

_MSG_RE = re.compile(r"^MSG(\d+)$", re.I)
_THR_RE = re.compile(r"^THR(\d+)$", re.I)
_P_RE = re.compile(r"^P(\d+)$", re.I)
_ENT_RE = re.compile(r"^ENT(\d+)$", re.I)
_EVENT_RE = re.compile(r"^EVENT(\d+)$", re.I)


def _max_from_series(values, pattern: re.Pattern) -> int:
    best = 0
    for val in values:
        if val is None or (isinstance(val, float) and pd.isna(val)):
            continue
        m = pattern.match(str(val).strip())
        if m:
            best = max(best, int(m.group(1)))
    return best


@dataclass
class IdAllocator:
    """Allocate new TEXT IDs above current database maximums."""

    msg: int = 0
    thr: int = 0
    participant: int = 0
    entity: int = 0
    event: int = 0
    _thread_cache: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_connection(cls, conn) -> "IdAllocator":
        from database import db_cursor

        alloc = cls()
        with db_cursor(conn) as cur:
            for sql in (
                "SELECT message_id FROM message_table WHERE message_id LIKE 'MSG%'",
                "SELECT message_id FROM triage WHERE message_id LIKE 'MSG%'",
            ):
                try:
                    cur.execute(sql)
                    alloc.msg = max(alloc.msg, _max_from_series((r["message_id"] for r in cur.fetchall()), _MSG_RE))
                except Exception:
                    pass

            for sql in (
                "SELECT thread_id FROM message_table WHERE thread_id LIKE 'THR%'",
                "SELECT thread_id FROM triage WHERE thread_id LIKE 'THR%'",
            ):
                try:
                    cur.execute(sql)
                    alloc.thr = max(alloc.thr, _max_from_series((r["thread_id"] for r in cur.fetchall()), _THR_RE))
                except Exception:
                    pass

            try:
                cur.execute("SELECT MAX(participant_id) AS m FROM participants")
                row = cur.fetchone()
                if row and row["m"] is not None:
                    alloc.participant = max(alloc.participant, int(row["m"]))
            except Exception:
                pass

            try:
                cur.execute("SELECT MAX(message_id) AS m FROM messages")
                row = cur.fetchone()
                if row and row["m"] is not None:
                    alloc.msg = max(alloc.msg, int(row["m"]))
            except Exception:
                pass

            try:
                cur.execute("SELECT MAX(thread_id) AS m FROM threads")
                row = cur.fetchone()
                if row and row["m"] is not None:
                    alloc.thr = max(alloc.thr, int(row["m"]))
            except Exception:
                pass

            try:
                cur.execute("SELECT entity_id FROM entities WHERE entity_id LIKE 'ENT%' LIMIT 500000")
                alloc.entity = max(
                    alloc.entity,
                    _max_from_series((r["entity_id"] for r in cur.fetchall()), _ENT_RE),
                )
            except Exception:
                pass

            try:
                cur.execute("SELECT event_id FROM events WHERE event_id LIKE 'EVENT%' LIMIT 500000")
                alloc.event = max(
                    alloc.event,
                    _max_from_series((r["event_id"] for r in cur.fetchall()), _EVENT_RE),
                )
            except Exception:
                pass

        return alloc

    def next_message_id(self) -> str:
        self.msg += 1
        return f"MSG{self.msg:04d}"

    def next_thread_id(self) -> str:
        self.thr += 1
        return f"THR{self.thr:04d}"

    def thread_id_for_key(self, key: str) -> str:
        if key not in self._thread_cache:
            self._thread_cache[key] = self.next_thread_id()
        return self._thread_cache[key]

    def next_participant_id(self) -> str:
        self.participant += 1
        return f"P{self.participant:04d}"

    def seed_entity_generator(self, id_gen) -> None:
        id_gen.entity = self.entity

    def seed_event_generator(self, id_gen) -> None:
        id_gen.event = self.event


def reassign_dataframe_ids(df: pd.DataFrame, alloc: IdAllocator) -> pd.DataFrame:
    """Remap message_id / thread_id / parent_message_id to DB-safe new IDs."""
    if df is None or df.empty:
        return df

    out = df.copy()
    thread_map: dict[str, str] = {}
    msg_map: dict[str, str] = {}

    for tid in out["thread_id"].dropna().astype(str).unique():
        t = str(tid).strip()
        if t and t.lower() not in ("nan", "none"):
            thread_map[t] = alloc.next_thread_id()

    for mid in out["message_id"].dropna().astype(str).unique():
        m = str(mid).strip()
        if m and m.lower() not in ("nan", "none"):
            msg_map[m] = alloc.next_message_id()

    out["thread_id"] = out["thread_id"].map(lambda x: thread_map.get(str(x).strip(), x) if pd.notna(x) else x)
    out["message_id"] = out["message_id"].map(lambda x: msg_map.get(str(x).strip(), x) if pd.notna(x) else x)

    def _map_parent(val):
        if val is None or (isinstance(val, float) and pd.isna(val)):
            return None
        s = str(val).strip()
        return msg_map.get(s, val)

    if "parent_message_id" in out.columns:
        out["parent_message_id"] = out["parent_message_id"].map(_map_parent)

    return out
