
import re

import pandas as pd

_MSG_RE = re.compile(r"^MSG(\d+)$", re.I)
_THR_RE = re.compile(r"^THR(\d+)$", re.I)
_P_RE = re.compile(r"^P(\d+)$", re.I)
_ENT_RE = re.compile(r"^ENT(\d+)$", re.I)
_EVENT_RE = re.compile(r"^EVENT(\d+)$", re.I)


def get_max_from_values(values, pattern):
    best = 0
    for val in values:
        if val is None:
            continue
        if isinstance(val, float) and pd.isna(val):
            continue
        text = str(val).strip()
        m = pattern.match(text)
        if m:
            num = int(m.group(1))
            if num > best:
                best = num
    return best


class IdAllocator:
    """Keeps counters for new message/thread/participant IDs."""

    def __init__(self):
        self.msg = 0
        self.thr = 0
        self.participant = 0
        self.entity = 0
        self.event = 0
        self._thread_cache = {}

    @classmethod
    def from_connection(cls, conn):
        from utils.database import db_cursor

        alloc = cls()
        with db_cursor(conn) as cur:
            msg_queries = [
                "SELECT message_id FROM message_table WHERE message_id LIKE 'MSG%'",
                "SELECT message_id FROM triage WHERE message_id LIKE 'MSG%'",
            ]
            for sql in msg_queries:
                try:
                    cur.execute(sql)
                    rows = cur.fetchall()
                    ids = []
                    for r in rows:
                        ids.append(r["message_id"])
                    current_max = get_max_from_values(ids, _MSG_RE)
                    if current_max > alloc.msg:
                        alloc.msg = current_max
                except Exception:
                    pass

            thr_queries = [
                "SELECT thread_id FROM message_table WHERE thread_id LIKE 'THR%'",
                "SELECT thread_id FROM triage WHERE thread_id LIKE 'THR%'",
            ]
            for sql in thr_queries:
                try:
                    cur.execute(sql)
                    rows = cur.fetchall()
                    ids = []
                    for r in rows:
                        ids.append(r["thread_id"])
                    current_max = get_max_from_values(ids, _THR_RE)
                    if current_max > alloc.thr:
                        alloc.thr = current_max
                except Exception:
                    pass

            try:
                cur.execute("SELECT MAX(participant_id) AS m FROM participants")
                row = cur.fetchone()
                if row and row["m"] is not None:
                    val = int(row["m"])
                    if val > alloc.participant:
                        alloc.participant = val
            except Exception:
                pass

            try:
                cur.execute("SELECT MAX(message_id) AS m FROM messages")
                row = cur.fetchone()
                if row and row["m"] is not None:
                    val = int(row["m"])
                    if val > alloc.msg:
                        alloc.msg = val
            except Exception:
                pass

            try:
                cur.execute("SELECT MAX(thread_id) AS m FROM threads")
                row = cur.fetchone()
                if row and row["m"] is not None:
                    val = int(row["m"])
                    if val > alloc.thr:
                        alloc.thr = val
            except Exception:
                pass

            try:
                cur.execute(
                    "SELECT entity_id FROM entities WHERE entity_id LIKE 'ENT%' LIMIT 500000"
                )
                rows = cur.fetchall()
                ids = []
                for r in rows:
                    ids.append(r["entity_id"])
                current_max = get_max_from_values(ids, _ENT_RE)
                if current_max > alloc.entity:
                    alloc.entity = current_max
            except Exception:
                pass

            try:
                cur.execute(
                    "SELECT event_id FROM events WHERE event_id LIKE 'EVENT%' LIMIT 500000"
                )
                rows = cur.fetchall()
                ids = []
                for r in rows:
                    ids.append(r["event_id"])
                current_max = get_max_from_values(ids, _EVENT_RE)
                if current_max > alloc.event:
                    alloc.event = current_max
            except Exception:
                pass

        return alloc

    def next_message_id(self):
        self.msg += 1
        return f"MSG{self.msg:04d}"

    def next_thread_id(self):
        self.thr += 1
        return f"THR{self.thr:04d}"

    def thread_id_for_key(self, key):
        if key not in self._thread_cache:
            new_id = self.next_thread_id()
            self._thread_cache[key] = new_id
        return self._thread_cache[key]

    def next_participant_id(self):
        self.participant += 1
        return f"P{self.participant:04d}"

    def seed_entity_generator(self, id_gen):
        id_gen.entity = self.entity

    def seed_event_generator(self, id_gen):
        id_gen.event = self.event


def map_parent_id(val, msg_map):
    if val is None:
        return None
    if isinstance(val, float) and pd.isna(val):
        return None
    s = str(val).strip()
    if s in msg_map:
        return msg_map[s]
    return val


def reassign_dataframe_ids(df, alloc):
    """Remap message_id and thread_id columns to new IDs."""
    if df is None or df.empty:
        return df

    out = df.copy()
    thread_map = {}
    msg_map = {}

    thread_values = out["thread_id"].dropna().astype(str).unique()
    for tid in thread_values:
        t = str(tid).strip()
        if t and t.lower() not in ("nan", "none"):
            thread_map[t] = alloc.next_thread_id()

    msg_values = out["message_id"].dropna().astype(str).unique()
    for mid in msg_values:
        m = str(mid).strip()
        if m and m.lower() not in ("nan", "none"):
            msg_map[m] = alloc.next_message_id()

    new_thread_ids = []
    for val in out["thread_id"]:
        if pd.isna(val):
            new_thread_ids.append(val)
        else:
            key = str(val).strip()
            if key in thread_map:
                new_thread_ids.append(thread_map[key])
            else:
                new_thread_ids.append(val)
    out["thread_id"] = new_thread_ids

    new_message_ids = []
    for val in out["message_id"]:
        if pd.isna(val):
            new_message_ids.append(val)
        else:
            key = str(val).strip()
            if key in msg_map:
                new_message_ids.append(msg_map[key])
            else:
                new_message_ids.append(val)
    out["message_id"] = new_message_ids

    if "parent_message_id" in out.columns:
        new_parents = []
        for val in out["parent_message_id"]:
            new_parents.append(map_parent_id(val, msg_map))
        out["parent_message_id"] = new_parents

    return out
