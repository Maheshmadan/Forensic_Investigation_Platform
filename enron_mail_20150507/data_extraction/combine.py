#### Merge normalized email + chat into unified message_table rows.


import re

import pandas as pd
from data_extraction.data_normalization import OUTPUT_COLUMNS


def extract_email(val):
    if pd.isna(val) or not str(val).strip():
        return None
    match = re.search(r"<([^>]+)>", str(val))
    if match:
        return match.group(1).strip().lower()
    val = str(val).strip().lower()
    if "@" in val:
        return val
    return None


def split_addresses(val):
    if pd.isna(val) or not str(val).strip():
        return []
    parts = re.split(r"[,;]", str(val))
    out = []
    for a in parts:
        a = a.strip()
        if a:
            out.append(a)
    return out


def most_common(series):
    counts = series.dropna().value_counts()
    if counts.empty:
        return None
    return counts.index[0]


def join_unique(series, sep="|"):
    vals = set()
    for v in series.dropna():
        s = str(v).strip()
        if s:
            vals.add(s)
    if not vals:
        return None
    sorted_vals = sorted(vals)
    return sep.join(sorted_vals)


def collect_list(series):
    vals = set()
    for v in series.dropna():
        s = str(v).strip()
        if s:
            vals.add(s)
    if not vals:
        return None
    return sorted(vals)


def make_email_to_pid_map(participant_df):
    out = {}
    emails = participant_df["email_address"].str.lower().str.strip()
    pids = participant_df["participant_id"]
    for email, pid in zip(emails, pids):
        out[email] = pid
    return out


def resolve_participant_ids(row, email_to_pid):
    emails = set()
    from_email = extract_email(row.get("from"))
    if from_email:
        emails.add(from_email)
    for field in ("to", "cc", "bcc"):
        for raw in split_addresses(row.get(field)):
            e = extract_email(raw)
            if not e:
                if "@" in raw:
                    e = raw.lower()
            if e:
                emails.add(e)
    pid_list = []
    for e in emails:
        if e in email_to_pid:
            pid_list.append(email_to_pid[e])
    return sorted(set(pid_list))


def build_thread_table(df, participant_df):
    """Legacy thread table for old extraction schema (conversation_id, email_subject)."""
    email_to_pid = make_email_to_pid_map(participant_df)
    df = df.copy()
    df["_pids"] = df.apply(resolve_participant_ids, axis=1, email_to_pid=email_to_pid)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    def agg_conversation(grp):
        all_pids = set()
        for pid_list in grp["_pids"]:
            if pid_list:
                for pid in pid_list:
                    all_pids.add(pid)
        all_pids_sorted = sorted(all_pids) if all_pids else None

        has_fwd = False
        fwd_col = grp["has_forward"].astype(str).str.lower()
        for val in fwd_col:
            if val in ("true", "1", "yes"):
                has_fwd = True
                break

        thread_depth = None
        if "thread_depth" in grp:
            thread_depth = grp["thread_depth"].max()

        return pd.Series(
            {
                "thread_key": most_common(grp["thread_key"]),
                "subject": most_common(grp["email_subject"]),
                "normalized_subject": most_common(grp["normalized_subject"]),
                "message_count": len(grp),
                "thread_depth": thread_depth,
                "first_message_timestamp": grp["date"].min(),
                "last_message_timestamp": grp["date"].max(),
                "participant_ids": all_pids_sorted,
                "source_type": join_unique(grp["source"]),
                "mailbox_owner": join_unique(grp["mailbox_owner"]),
                "has_forward": has_fwd,
                "thread_chain": collect_list(grp["thread_chain"]),
                "attachment_ids": collect_list(grp["attachment_id"]),
            }
        )

    thread_df = df.groupby("conversation_id", sort=False).apply(agg_conversation).reset_index()
    thread_ids = []
    for i in range(len(thread_df)):
        thread_ids.append("THREAD_{:06d}".format(i + 1))
    thread_df.insert(0, "thread_id", thread_ids)
    col_order = [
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
    return thread_df[col_order]


def _s(val):
    if val is None:
        return None
    if isinstance(val, float) and pd.isna(val):
        return None
    s = str(val).strip()
    if not s:
        return None
    if s.lower() in ("nan", "none"):
        return None
    return s


def chat_dataframe_to_schema(chat_df, alloc):
    """Map chats.chat_normalization() output to OUTPUT_COLUMNS with MSG/THR IDs."""
    rows = []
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
        members = []
        for m in [sender, to_raw]:
            if m:
                members.append(m)
        members = sorted(set(members))
        thread_key = "|".join(members)
        thread_id = alloc.thread_id_for_key("chat:" + thread_key)
        mid = alloc.next_message_id()
        if sender and "@" in sender:
            local = sender.split("@", 1)[0]
        else:
            local = sender
        if local:
            sender_name = local.replace(".", " ").replace("_", " ").title()
        else:
            sender_name = None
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
    email_df,
    chat_df,
    alloc,
    reassign_email_ids=True,
):
    from ingest.id_allocator import reassign_dataframe_ids

    parts = []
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
