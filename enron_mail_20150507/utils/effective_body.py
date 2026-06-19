import re
import sys
from pathlib import Path

import pandas as pd

from data_extraction.data_normalization import compact_clean_body, normalize_whitespace

_ROOT = Path(__file__).resolve().parent.parent
MESSAGE_TABLE_PATH = _ROOT / "message_table.csv"
OUTPUT_PATH = _ROOT / "effective_body.csv"

NA_VALUES = {"", "NA", "nan", "None", "none", "NaN"}


def has_text(val):
    if val is None:
        return False
    if isinstance(val, float) and pd.isna(val):
        return False
    s = str(val).strip()
    if not s:
        return False
    if s in NA_VALUES:
        return False
    return True


def as_text(val):
    if not has_text(val):
        return ""
    return str(val).strip()


def parse_forward_meta(text):
    """Try to get forwarded author name and date string from thread_body."""
    if not has_text(text):
        return None, None

    s = str(text)

    m = re.search(
        r"Forwarded by\s+(.+?)\s+on\s+(\d{1,2}/\d{1,2}/\d{4}[^\n]*)",
        s,
        re.I,
    )
    if m:
        author = m.group(1).strip()
        date_str = m.group(2).strip()
        return author, date_str

    m = re.search(
        r"-----Original Message-----\s*From:\s*(.+?)\s+Sent:\s*(.+?)(?:\s+To:|\n)",
        s,
        re.I | re.S,
    )
    if m:
        author = m.group(1).strip()
        date_str = m.group(2).strip()
        return author, date_str

    m = re.search(r"From:\s*(.+?)\s+Sent:\s*(.+?)(?:\s+To:|\n)", s, re.I | re.S)
    if m:
        author = m.group(1).strip()
        date_str = m.group(2).strip()
        return author, date_str

    return None, None


def parse_date_str(date_str):
    if not has_text(date_str):
        return None
    dt = pd.to_datetime(date_str, errors="coerce", utc=True)
    if pd.isna(dt):
        return None
    return dt


def build_effective_body(
    message_path=MESSAGE_TABLE_PATH,
    output_path=OUTPUT_PATH,
    df=None,
    drop_empty=True,
    verbose=True,
):
    if df is None:
        if verbose:
            print(f"loading {message_path} ...")
        df = pd.read_csv(message_path, low_memory=False)
        if verbose:
            print(f"loaded {len(df)} rows")
    else:
        df = df.copy()

    df["date_utc"] = pd.to_datetime(df["date_utc"], errors="coerce", utc=True)

    df["effective_body"] = ""
    df["body_source"] = ""
    df["source_author"] = None
    df["forwarded_author"] = None
    df["forwarded_author_date"] = None

    msg_index = df.set_index("message_id", drop=False)

    use_clean = df["clean_body"].apply(has_text)
    clean_rows = df.loc[use_clean, "clean_body"]
    for idx in clean_rows.index:
        body_text = str(clean_rows.loc[idx]).strip()
        df.at[idx, "effective_body"] = body_text
        df.at[idx, "body_source"] = "clean_body"
    if verbose:
        print(f"pass 1 clean_body: {use_clean.sum()}")

    empty_mask = ~df["effective_body"].apply(has_text)
    thread_prev_count = 0

    for idx in df[empty_mask].index:
        row = df.loc[idx]
        parent_id = row.get("parent_message_id")
        if not has_text(parent_id):
            continue

        parts = []
        source_id = None
        cur = str(parent_id).strip()
        seen = set()

        while has_text(cur) and cur not in seen and cur in msg_index.index:
            seen.add(cur)
            parent_row = msg_index.loc[cur]
            p_body = as_text(parent_row.get("clean_body"))
            if p_body:
                parts.append(p_body)
                if source_id is None:
                    source_id = cur
            cur = parent_row.get("parent_message_id")
            if has_text(cur):
                cur = str(cur).strip()
            else:
                break

        if parts:
            parts.reverse()
            df.at[idx, "effective_body"] = " ".join(parts)
            df.at[idx, "body_source"] = "thread_previous_clean_body"
            df.at[idx, "source_author"] = source_id
            if source_id and source_id in msg_index.index:
                df.at[idx, "forwarded_author_date"] = msg_index.loc[source_id]["date_utc"]
            thread_prev_count += 1

    if verbose:
        print(f"pass 2 thread_previous_clean_body: {thread_prev_count}")

    empty_mask = ~df["effective_body"].apply(has_text)
    thread_extract_count = 0
    forward_author_parsed = 0

    for idx in df[empty_mask].index:
        row = df.loc[idx]
        tb = as_text(row.get("thread_body"))
        if not tb:
            continue

        body = compact_clean_body(tb)
        if not body:
            body = normalize_whitespace(tb)

        if not has_text(body):
            continue

        df.at[idx, "effective_body"] = body
        df.at[idx, "body_source"] = "thread_forward_extract"
        thread_extract_count += 1

        author, sent = parse_forward_meta(tb)
        if author:
            df.at[idx, "forwarded_author"] = author
            forward_author_parsed += 1
            dt = parse_date_str(sent)
            if dt is not None:
                df.at[idx, "forwarded_author_date"] = dt

    if verbose:
        print(f"pass 3 thread_forward_extract: {thread_extract_count}")

    empty_mask = ~df["effective_body"].apply(has_text)
    thread_combine_count = 0

    for thread_id, grp in df[empty_mask].groupby("thread_id"):
        if not has_text(thread_id):
            continue

        full_thread = df[df["thread_id"] == thread_id].sort_values("date_utc")
        for idx in grp.index:
            row = df.loc[idx]
            cur_date = row["date_utc"]
            earlier = full_thread[full_thread["date_utc"] < cur_date]
            parts = []
            source_id = None
            for _, prev in earlier.iterrows():
                ptxt = as_text(prev.get("clean_body"))
                if ptxt:
                    parts.append(ptxt)
                    if source_id is None:
                        source_id = prev["message_id"]
            if parts:
                df.at[idx, "effective_body"] = " ".join(parts)
                df.at[idx, "body_source"] = "thread_previous_clean_body"
                df.at[idx, "source_author"] = source_id
                if source_id and source_id in msg_index.index:
                    df.at[idx, "forwarded_author_date"] = msg_index.loc[source_id]["date_utc"]
                thread_combine_count += 1

    if verbose:
        print(f"pass 4 thread date combine: {thread_combine_count}")

    empty_mask = ~df["effective_body"].apply(has_text)
    raw_count = 0

    for idx in df[empty_mask].index:
        raw = as_text(df.at[idx, "raw_body_combined"])
        if not raw:
            continue
        body = compact_clean_body(raw)
        if not body:
            normalized = normalize_whitespace(raw)
            body = compact_clean_body(normalized)
        if has_text(body):
            df.at[idx, "effective_body"] = body
            df.at[idx, "body_source"] = "raw_body_combined"
            raw_count += 1

    if verbose:
        print(f"pass 5 raw_body_combined: {raw_count}")

    still_empty = (
        df["effective_body"].isna()
        | (df["effective_body"].astype(str).str.strip() == "")
    )
    empty_ids = df.loc[still_empty, "message_id"].tolist()
    dropped = still_empty.sum()

    if drop_empty and dropped:
        if verbose:
            print(f"dropping {dropped} rows with no effective_body")
        df = df[~still_empty].copy()

    if verbose:
        print("\n========== VALIDATION ==========")
        bad = df[
            df["effective_body"].isna()
            | (df["effective_body"].astype(str).str.strip() == "")
        ]
        print(f"CHECK 1 empty effective_body: {len(bad)} (expected 0)")
        print("\nCHECK 2 body_source counts:")
        print(df["body_source"].value_counts(dropna=False))
        fwd = df[df["email_type"].astype(str).str.contains("forward", case=False, na=False)]
        no_parent = fwd["parent_message_id"].isna() | ~fwd["parent_message_id"].apply(has_text)
        print(f"\nCHECK 3 forward rows without parent_message_id: {no_parent.sum()} / {len(fwd)}")
        print("\nCHECK 4 effective_body length stats:")
        print(df["effective_body"].str.len().describe())
        print("\nCHECK 5 sample rows:")
        cols = [
            "message_id",
            "email_type",
            "body_source",
            "clean_body",
            "effective_body",
            "forwarded_author",
            "source_author",
        ]
        sample_size = min(20, len(df))
        print(df[cols].sample(sample_size, random_state=42).to_string())
        print("\n========== SUMMARY ==========")
        print(f"Total rows processed: {len(df)}")
        print(f"Count using clean_body: {(df['body_source'] == 'clean_body').sum()}")
        print(f"Count using thread_previous_clean_body: {(df['body_source'] == 'thread_previous_clean_body').sum()}")
        print(f"Count using thread_forward_extract: {(df['body_source'] == 'thread_forward_extract').sum()}")
        print(f"Count using raw_body_combined: {(df['body_source'] == 'raw_body_combined').sum()}")
        print(f"Count with forwarded_author parsed: {df['forwarded_author'].apply(has_text).sum()}")
        print(f"Rows dropped (no body): {dropped}")
        print("\nmessage_ids where effective_body is still empty (should be none):")
        if empty_ids:
            print(empty_ids)
        else:
            print("[]")

    if output_path:
        if verbose:
            print(f"\nsaving {output_path} ...")
        df.to_csv(output_path, index=False)
        if verbose:
            print("done")

    return df


def build_effective_body_from_dataframe(df, drop_empty=False):
    """In-memory effective_body for ingest orchestrator."""
    result = build_effective_body(
        df=df,
        output_path=None,
        drop_empty=drop_empty,
        verbose=False,
    )
    return result
