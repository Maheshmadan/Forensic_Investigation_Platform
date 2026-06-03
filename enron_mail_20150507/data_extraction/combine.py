#### Merge normalized email + chat into unified message_table rows.


from __future__ import annotations
from typing import TYPE_CHECKING, Optional
import pandas as pd
from data_extraction.data_normalization import OUTPUT_COLUMNS
if TYPE_CHECKING:
    from ingest.id_allocator import IdAllocator
import re  # noqa: E402


def extract_email(val):
    if pd.isna(val) or not str(val).strip():
        return None
    match = re.search(r"<([^>]+)>", str(val))
    if match:
        return match.group(1).strip().lower()
    val = str(val).strip().lower()
    return val if "@" in val else None


def split_addresses(val):
    if pd.isna(val) or not str(val).strip():
        return []
    return [a.strip() for a in re.split(r"[,;]", str(val)) if a.strip()]


def most_common(series):
    counts = series.dropna().value_counts()
    return counts.index[0] if not counts.empty else None


def join_unique(series, sep="|"):
    vals = sorted({str(v) for v in series.dropna() if str(v).strip()})
    return sep.join(vals) if vals else None


def collect_list(series):
    return sorted({str(v) for v in series.dropna() if str(v).strip()}) or None


def make_email_to_pid_map(participant_df: pd.DataFrame) -> dict:
    return dict(
        zip(
            participant_df["email_address"].str.lower().str.strip(),
            participant_df["participant_id"],
        )
    )


def resolve_participant_ids(row, email_to_pid: dict) -> list:
    emails = set()
    from_email = extract_email(row.get("from"))
    if from_email:
        emails.add(from_email)
    for field in ("to", "cc", "bcc"):
        for raw in split_addresses(row.get(field)):
            e = extract_email(raw) or (raw.lower() if "@" in raw else None)
            if e:
                emails.add(e)
    return sorted({email_to_pid[e] for e in emails if e in email_to_pid})


def build_thread_table(df: pd.DataFrame, participant_df: pd.DataFrame) -> pd.DataFrame:
    """Legacy thread table for old extraction schema (conversation_id, email_subject)."""
    email_to_pid = make_email_to_pid_map(participant_df)
    df = df.copy()
    df["_pids"] = df.apply(resolve_participant_ids, axis=1, email_to_pid=email_to_pid)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    def agg_conversation(grp):
        all_pids = sorted({pid for pid_list in grp["_pids"] for pid in (pid_list or [])})
        has_fwd = bool(grp["has_forward"].astype(str).str.lower().isin({"true", "1", "yes"}).any())
        return pd.Series(
            {
                "thread_key": most_common(grp["thread_key"]),
                "subject": most_common(grp["email_subject"]),
                "normalized_subject": most_common(grp["normalized_subject"]),
                "message_count": len(grp),
                "thread_depth": grp["thread_depth"].max() if "thread_depth" in grp else None,
                "first_message_timestamp": grp["date"].min(),
                "last_message_timestamp": grp["date"].max(),
                "participant_ids": all_pids if all_pids else None,
                "source_type": join_unique(grp["source"]),
                "mailbox_owner": join_unique(grp["mailbox_owner"]),
                "has_forward": has_fwd,
                "thread_chain": collect_list(grp["thread_chain"]),
                "attachment_ids": collect_list(grp["attachment_id"]),
            }
        )

    thread_df = df.groupby("conversation_id", sort=False).apply(agg_conversation).reset_index()
    thread_df.insert(0, "thread_id", [f"THREAD_{i + 1:06d}" for i in range(len(thread_df))])
    return thread_df[
        [
            "thread_id",
            "thread_key",
            "conversation_id",
            "subject",
            "normalized_subject",
            "message_count",
            "thread_depth",
            "first_message_timestamp",
            "last_message_timestamp",
            "participant_ids",
            "source_type",
            "mailbox_owner",
            "has_forward",
            "thread_chain",
            "attachment_ids",
        ]
    ]


def _s(val) -> Optional[str]:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    s = str(val).strip()
    return s if s and s.lower() not in ("nan", "none") else None


def chat_dataframe_to_schema(chat_df: pd.DataFrame, alloc: "IdAllocator") -> pd.DataFrame:
    """Map chats.chat_normalization() output to OUTPUT_COLUMNS with MSG/THR IDs."""
    rows: list[dict] = []
    for _, r in chat_df.iterrows():
        sender = _s(r.get("from"))
        to_raw = _s(r.get("to"))
        body = _s(r.get("body"))
        if not sender and not body:
            continue
        ts = r.get("time")
        if hasattr(ts, "isoformat"):
            date_utc = ts.isoformat()
        else:
            date_utc = _s(ts)
        members = sorted({m for m in [sender, to_raw] if m})
        thread_key = "|".join(members)
        thread_id = alloc.thread_id_for_key(f"chat:{thread_key}")
        mid = alloc.next_message_id()
        local = sender.split("@", 1)[0] if sender and "@" in sender else sender
        sender_name = local.replace(".", " ").replace("_", " ").title() if local else None
        rows.append(
            {
                "message_id": mid,
                "source_message_id": mid,
                "thread_id": thread_id,
                "parent_message_id": None,
                "forward_depth": 1,
                "date_utc": date_utc,
                "from_email": sender,
                "to_email": to_raw,
                "cc": None,
                "bcc": None,
                "subject": "(chat message)",
                "sender_name": sender_name,
                "receiver_names": None,
                "owner": None,
                "clean_body": body,
                "thread_body": None,
                "raw_body_combined": body,
                "raw_data": None,
                "folder_path": None,
                "email_type": "chat",
                "has_attachment": False,
                "attachment_count": 0,
                "duplicate_flag": False,
                "near_duplicate_flag": False,
                "parse_failure": False,
            }
        )

    if not rows:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    out = pd.DataFrame(rows)
    for col in OUTPUT_COLUMNS:
        if col not in out.columns:
            out[col] = None
    return out[OUTPUT_COLUMNS]


def combine_unified_messages(
    email_df: Optional[pd.DataFrame],
    chat_df: Optional[pd.DataFrame],
    alloc: "IdAllocator",
    *,
    reassign_email_ids: bool = True,
) -> pd.DataFrame:
    from ingest.id_allocator import reassign_dataframe_ids

    parts: list[pd.DataFrame] = []
    if email_df is not None and not email_df.empty:
        email_part = email_df.copy()
        if "source" not in email_part.columns:
            email_part["source"] = "email"
        else:
            email_part["source"] = email_part["source"].fillna("email")
        parts.append(email_part)
    if chat_df is not None and not chat_df.empty:
        parts.append(chat_dataframe_to_schema(chat_df, alloc))

    if not parts:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    combined = pd.concat(parts, ignore_index=True)
    if reassign_email_ids:
        combined = reassign_dataframe_ids(combined, alloc)
    for col in OUTPUT_COLUMNS:
        if col not in combined.columns:
            combined[col] = None
    return combined[OUTPUT_COLUMNS]
