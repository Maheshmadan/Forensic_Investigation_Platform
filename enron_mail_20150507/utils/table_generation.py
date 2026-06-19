import ast
import re
import sys
from datetime import datetime, timezone
from email.utils import getaddresses

import pandas as pd

from data_extraction.data_normalization import (
    normalize_email_address,
    normalize_address_list,
    parse_display_name,
)

NA_VALUES = {"", "NA", "nan", "None", "none", "[]"}

MAILBOX_NAME_MAP = {
    "arnold-j": "John Arnold",
    "geaccone-t": "Tracy Geaccone",
}


def is_na(val):
    if val is None:
        return True
    if isinstance(val, float) and pd.isna(val):
        return True
    s = str(val).strip()
    if s in NA_VALUES:
        return True
    return False


def parse_email_field(val):
    if is_na(val):
        return []
    if isinstance(val, list):
        return normalize_address_list(val)
    s = str(val).strip()
    if s.startswith("["):
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, list):
                return normalize_address_list(parsed)
        except (ValueError, SyntaxError):
            pass
    return normalize_address_list(s)


def clean_email_address(raw):
    if is_na(raw):
        return ""

    s = str(raw).strip()
    s = re.sub(r"\(e-?mail\)", "", s, flags=re.I)

    for _name, addr in getaddresses([s]):
        addr = normalize_email_address(addr)
        if addr and "@" in addr and not addr.startswith("/"):
            addr = _fix_local_part(addr)
            if addr:
                return addr

    m = re.search(r'["\']([^"\']+)["\']?\s*@([\w.-]+)', s, re.I)
    if m:
        local = m.group(1).lower().replace(" ", ".")
        local = re.sub(r"[^a-z0-9._+-]", "", local)
        local = re.sub(r"\.(illinois_power|enron_development|mailman).*$", "", local, flags=re.I)
        if local and not re.match(r"^[\.\-]+$", local):
            email = f"{local}@{m.group(2).lower()}"
            return _fix_local_part(email)

    m = re.search(r"([a-z0-9][a-z0-9._+-]*@[a-z0-9.-]+\.[a-z]{2,})", s.lower())
    if m:
        return _fix_local_part(normalize_email_address(m.group(1)))

    return ""


def _fix_local_part(email):
    if not email or "@" not in email:
        return ""
    local, domain = email.split("@", 1)
    local = local.strip(".'\"")
    local = re.sub(r"^\.*", "", local)
    local = re.sub(r"\(e-?mail\)", "", local, flags=re.I)
    if not local:
        return ""
    if re.match(r"^[\.\'\-]+$", local):
        return ""
    if local.startswith("/"):
        return ""
    return f"{local}@{domain}"


def title_case_name(name):
    if not name:
        return ""
    parts = []
    for word in name.split():
        upper = word.upper()
        if upper in ("II", "III", "IV", "JR", "SR"):
            if upper in ("JR", "SR"):
                parts.append(upper)
            else:
                parts.append(word.title())
        elif "-" in word:
            subparts = []
            for p in word.split("-"):
                if p:
                    subparts.append(p.capitalize())
            parts.append("-".join(subparts))
        elif "'" in word:
            bits = word.split("'", 1)
            parts.append(bits[0].capitalize() + "'" + bits[1].capitalize())
        else:
            parts.append(word.capitalize())
    return " ".join(parts)


def name_from_local_part(email):
    if not email or "@" not in email:
        return ""
    local = email.split("@", 1)[0]
    local = local.strip(".'\"")
    if not local:
        return ""
    if local.startswith("/"):
        return ""
    if local.startswith("."):
        return ""

    local = re.split(r"[/\\]", local)[0]
    local = re.sub(r"\.(illinois_power|enron_development|e-mail|mailman|enronxgate).*$", "", local, flags=re.I)

    bits = re.split(r"[._+-]+", local)
    clean_bits = []
    for b in bits:
        if b and b not in ("e", "mail", "email"):
            clean_bits.append(b)
    bits = clean_bits
    if not bits:
        return ""

    if len(bits) == 1 and "-" in local:
        a, b = local.split("-", 1)
        if a and b and len(b) <= 2:
            return title_case_name(f"{b} {a}")

    if len(bits) == 1:
        key = local.lower()
        if key in MAILBOX_NAME_MAP:
            return MAILBOX_NAME_MAP[key]
        if len(bits[0]) > 2 and bits[0].isalpha():
            return bits[0].capitalize()
        return ""

    name_parts = bits[:3]
    return title_case_name(" ".join(name_parts))


def is_bad_display_name(name):
    if not name:
        return True
    if len(name.strip()) < 2:
        return True
    n = name.strip()
    low = n.lower()
    if low in ("mailto", "notes", "communications", "listmanager"):
        return True
    if len(n) <= 2 and n.isalpha():
        return True
    bad_bits = (
        "mailto:", "[notes:", "/ou=", "/o=enron", "@enron", " on 20",
        "imceanotes", " at enron", " at ccmail", "(e-mail)", "(ps",
    )
    for b in bad_bits:
        if b in low:
            return True
    if "@" in n:
        return True
    if re.match(r'^[\s"\'.]+$', n):
        return True
    if re.match(r"^[/\\]", n):
        return True
    return False


def clean_display_name(raw_name, email):

    if is_na(raw_name):
        raw = ""
    else:
        raw = str(raw_name).strip()
    email = clean_email_address(email)

    name = ""

    m = re.match(r'^["\']([^"\']+)["\']?\s*@', raw, re.I)
    if m:
        name = m.group(1).strip()

    if not name:
        m = re.match(r'^["\']?([^"\']+?)["\']?\s+at\s+', raw, re.I)
        if m:
            name = m.group(1).strip()

    if not name:
        name = parse_display_name(raw)
        if is_bad_display_name(name):
            if email:
                name = parse_display_name(f"{raw} <{email}>")
            else:
                name = ""

    if not name or is_bad_display_name(name):
        m = re.match(r'^["\']?([^/@"]+)', raw)
        if m:
            chunk = m.group(1).strip()
            if chunk and "@" not in chunk:
                name = chunk

    if name:
        name = re.sub(r"\s+on\s+\d{1,2}/\d{1,2}/\d{2,4}.*$", "", name, flags=re.I)
        name = re.sub(r"\s+on\s+behalf\s+of\s+.*$", "", name, flags=re.I)

    name = re.sub(r"\s*\(E-?mail[^)]*\)", "", name, flags=re.I)
    name = re.sub(r"\s*\(work\)", "", name, flags=re.I)
    name = re.sub(r"\[mailto:[^\]]+\]", "", name, flags=re.I)
    name = re.sub(r"\[notes:[^\]]*", "", name, flags=re.I)
    name = re.sub(r"\\+", "", name)

    if "/" in name:
        name = name.split("/")[0].strip()

    if "," in name and "@" not in name:
        parts = name.split(",", 1)
        part0 = parts[0].strip()
        part1 = parts[1].strip()
        if part0 and part1:
            name = f"{part1} {part0}"

    name = re.sub(r"\[mailto:[^\]]+\]", "", name, flags=re.I)
    if "," in name:
        parts = name.split(",", 1)
        part0 = parts[0].strip()
        part1 = parts[1].strip()
        if part0 and part1 and "@" not in name:
            name = f"{part1} {part0}"

    name = re.sub(r"\.(illinois_power|enron_development|enronxgate).*$", "", name, flags=re.I)
    name = name.strip().strip('"').strip("'").strip(".")
    name = re.sub(r"^['\"\s]+|['\"\s]+$", "", name)
    name = name.replace("\\(", "(").replace("\\)", ")")
    name = re.sub(r"\s+", " ", name).strip()

    if is_bad_display_name(name):
        name = name_from_local_part(email)

    if is_bad_display_name(name):
        return ""

    return title_case_name(name)


def get_organization(email):
    if not email or "@" not in email:
        return ""
    domain = email.split("@", 1)[1].lower()
    org_map = {
        "enron.com": "Enron",
        "aol.com": "AOL",
        "us.andersen.com": "Andersen",
        "yahoo.com": "Yahoo",
        "hotmail.com": "Hotmail",
        "dynegy.com": "Dynegy",
    }
    if domain in org_map:
        return org_map[domain]
    return domain.split(".")[0].capitalize()


def name_lookup_key(name):
    cleaned = clean_display_name(name, "")
    if cleaned:
        return cleaned.lower()
    raw = str(name or "").lower().strip()
    return re.sub(r"\s+", " ", raw)


def build_canonical_map(all_emails):
    emails = []
    for e in all_emails:
        e = clean_email_address(e)
        if e and "@" in e and not e.startswith("/"):
            emails.append(e)

    canon = {}
    for e in emails:
        canon[e] = e

    dotted_index = {}

    for email in emails:
        local, domain = email.split("@", 1)
        if "." in local:
            first, last = local.split(".", 1)
            if first and last:
                key = (domain, (first[0] + last).lower())
                if key not in dotted_index:
                    dotted_index[key] = email

    for email in emails:
        local, domain = email.split("@", 1)
        if "." not in local:
            key = (domain, local.lower())
            if key in dotted_index:
                canon[email] = dotted_index[key]

    return canon


def collect_name_to_email(df):
    mapping = {}
    has_at = df["from_email"].astype(str).str.contains("@", na=False)
    from_rows = df.loc[has_at, "from_email"]
    name_rows = df.loc[has_at, "sender_name"]
    for from_raw, sender_name in zip(from_rows, name_rows):
        email = clean_email_address(from_raw)
        if not email:
            continue
        keys = (name_lookup_key(from_raw), name_lookup_key(sender_name))
        for key in keys:
            if key and key not in mapping:
                mapping[key] = email
    return mapping


def resolve_email(raw_email, raw_name, name_to_email):
    email = clean_email_address(raw_email)
    if email and "@" in email:
        return email

    if is_na(raw_email):
        lookup_raw = raw_name
    else:
        lookup_raw = raw_email
    key = name_lookup_key(lookup_raw)
    if key and key in name_to_email:
        return name_to_email[key]

    display = clean_display_name(raw_name or raw_email, "")
    if display:
        slug = re.sub(r"[^a-z0-9]+", ".", display.lower()).strip(".")
        if slug:
            return f"{slug}@unknown.local"
    return ""


def explode_participant_links(df, name_to_email):
    print("extracting participant links...")
    rows = []
    n = len(df)

    for i, row in enumerate(df.itertuples(index=False)):
        if i > 0 and i % 25000 == 0:
            print(f"  {i}/{n} messages...")

        msg_id = row.message_id
        dt = row.date_utc

        from_email = resolve_email(row.from_email, row.sender_name, name_to_email)
        if from_email:
            raw_name = str(row.from_email or row.sender_name or "")
            rows.append({
                "message_id": msg_id,
                "role": "from",
                "email": from_email,
                "raw_name": raw_name,
                "date_utc": dt,
            })

        recv_parts = []
        for p in str(row.receiver_names or "").split(","):
            p = p.strip()
            if p:
                recv_parts.append(p)

        to_list = parse_email_field(row.to_email)
        for j, raw in enumerate(to_list):
            if j < len(recv_parts):
                raw_name = recv_parts[j]
            else:
                raw_name = raw
            email = resolve_email(raw, raw_name, name_to_email)
            if email:
                rows.append({
                    "message_id": msg_id,
                    "role": "to",
                    "email": email,
                    "raw_name": raw_name or raw,
                    "date_utc": dt,
                })

        cc_list = parse_email_field(row.cc)
        for raw in cc_list:
            email = resolve_email(raw, raw, name_to_email)
            if email:
                rows.append({
                    "message_id": msg_id,
                    "role": "cc",
                    "email": email,
                    "raw_name": raw,
                    "date_utc": dt,
                })

        bcc_list = parse_email_field(row.bcc)
        for raw in bcc_list:
            email = resolve_email(raw, raw, name_to_email)
            if email:
                rows.append({
                    "message_id": msg_id,
                    "role": "bcc",
                    "email": email,
                    "raw_name": raw,
                    "date_utc": dt,
                })

    links = pd.DataFrame(rows)
    print(f"  {len(links)} participant links")
    return links


def _score_display_name(n):
    words = n.split()
    penalty = 0
    if len(words) > 1 and len(words[-1]) == 1:
        penalty = 1
    return (len(words) - penalty, len(n))


def _best_name_from_series(series):
    names = []
    for n in series:
        if n and not is_bad_display_name(n):
            names.append(n)
    if not names:
        return ""
    best = names[0]
    best_score = _score_display_name(best)
    for n in names[1:]:
        score = _score_display_name(n)
        if score > best_score:
            best = n
            best_score = score
    return best


def build_participants(links, canonical_map, participant_id_start=1):
    print("building participants...")
    links = links.copy()

    normalized_emails = []
    for e in links["email"]:
        cleaned = clean_email_address(e)
        if cleaned in canonical_map:
            normalized_emails.append(canonical_map[cleaned])
        else:
            normalized_emails.append(cleaned)
    links["email"] = normalized_emails
    links["normalized_email"] = normalized_emails

    display_names = []
    for i in range(len(links)):
        raw_name = links.iloc[i]["raw_name"]
        norm_email = links.iloc[i]["normalized_email"]
        display_names.append(clean_display_name(raw_name, norm_email))
    links["display_name"] = display_names

    ingested_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    grouped = links.groupby("normalized_email", sort=True).agg(
        display_name=("display_name", _best_name_from_series),
        raw_name=("raw_name", "first"),
        first_seen_date=("date_utc", "min"),
        last_seen_date=("date_utc", "max"),
        message_count=("message_id", "nunique"),
    ).reset_index()

    missing = grouped["display_name"].isna() | (grouped["display_name"] == "")
    for idx in grouped.index[missing]:
        norm = grouped.at[idx, "normalized_email"]
        grouped.at[idx, "display_name"] = name_from_local_part(norm)

    start = int(participant_id_start)
    participant_ids = []
    for i in range(len(grouped)):
        participant_ids.append(f"P{start + i:04d}")
    grouped["participant_id"] = participant_ids
    grouped["email_address"] = grouped["normalized_email"]

    orgs = []
    for e in grouped["normalized_email"]:
        orgs.append(get_organization(e))
    grouped["organization"] = orgs
    grouped["ingested_at"] = ingested_at

    participants_df = grouped[[
        "participant_id", "display_name", "raw_name", "email_address",
        "normalized_email", "organization", "first_seen_date", "last_seen_date",
        "message_count", "ingested_at",
    ]]

    print(f"  participants: {len(participants_df)}")
    return participants_df


def build_message_participants(links, participants_df, canonical_map):
    print("building message_participants...")
    links = links.copy()

    cleaned_emails = []
    for e in links["email"]:
        cleaned_emails.append(clean_email_address(e))
    links["email"] = cleaned_emails

    normalized_emails = []
    for e in links["email"]:
        if e in canonical_map:
            normalized_emails.append(canonical_map[e])
        else:
            normalized_emails.append(e)
    links["normalized_email"] = normalized_emails

    pid_map = {}
    for norm, pid in zip(participants_df["normalized_email"], participants_df["participant_id"]):
        pid_map[norm] = pid

    participant_ids = []
    for norm in links["normalized_email"]:
        participant_ids.append(pid_map.get(norm))
    links["participant_id"] = participant_ids
    links = links.dropna(subset=["participant_id"])

    mp_df = links[["message_id", "participant_id", "role"]].drop_duplicates()
    print(f"  message_participants: {len(mp_df)}")
    return mp_df


def build_threads(df, mp_df):
    print("building threads...")

    msg_thread = df.set_index("message_id")["thread_id"]
    mp = mp_df.copy()
    mp["thread_id"] = mp["message_id"].map(msg_thread)
    part_counts = mp.groupby("thread_id")["participant_id"].nunique()

    agg = df.groupby("thread_id", sort=False).agg(
        start_date_utc=("date_utc", "min"),
        end_date_utc=("date_utc", "max"),
        message_count=("message_id", "count"),
        max_forward_depth=("forward_depth", "max"),
        source=("source", "first"),
    ).reset_index()

    agg["participant_count"] = agg["thread_id"].map(part_counts).fillna(0).astype(int)
    agg["max_forward_depth"] = agg["max_forward_depth"].fillna(1).astype(int)

    parent_na = df["parent_message_id"].isna() | df["parent_message_id"].astype(str).isin(NA_VALUES)
    roots = df[parent_na].sort_values("date_utc").groupby("thread_id", sort=False).first()

    agg["source_thread_id"] = agg["thread_id"].map(roots["source_message_id"])
    agg["subject"] = agg["thread_id"].map(roots["subject"])

    is_chat = agg["source"].astype(str).str.lower() == "chat"
    agg.loc[is_chat, "source_thread_id"] = None
    agg.loc[is_chat, "subject"] = None

    for col in ("source_thread_id", "subject"):
        agg[col] = agg[col].where(~agg[col].astype(str).isin(NA_VALUES), None)

    threads_df = agg[[
        "thread_id", "source_thread_id", "subject",
        "start_date_utc", "end_date_utc", "message_count",
        "participant_count", "max_forward_depth", "source",
    ]]

    print(f"  threads: {len(threads_df)}")
    return threads_df


def count_bad_names(series):
    total = 0
    for x in series:
        if is_bad_display_name(str(x)):
            total += 1
    return total


def verify_results(messages_df, threads_df, participants_df, mp_df, before_df=None):

    msg_threads = set(messages_df["thread_id"].dropna().unique())
    tbl_threads = set(threads_df["thread_id"].unique())

    msg_with_participant = mp_df["message_id"].nunique()

    dupes = mp_df.duplicated(subset=["message_id", "participant_id", "role"]).sum()

    bad_now = count_bad_names(participants_df["display_name"])

    if before_df is not None:
        bad_before = count_bad_names(before_df["display_name"])


def print_before_after(before_df, after_df, n=30):

    before_df = before_df.copy()
    bad_flags = []
    for x in before_df["display_name"]:
        bad_flags.append(is_bad_display_name(str(x)))
    before_df["_bad"] = bad_flags
    sample = before_df[before_df["_bad"]].head(n)
    if len(sample) < n:
        sample_size = min(n, len(before_df))
        sample = before_df.sample(sample_size, random_state=7)

    after_map = after_df.set_index("normalized_email")["display_name"].to_dict()
    for _, row in sample.iterrows():
        old = row["display_name"]
        new = after_map.get(row["normalized_email"], "?")


def generate_tables_from_df(
    df,
    participant_id_start=1,
    output_dir=None,
    verbose=True,
):
    """Build participants, message_participants, threads from in-memory message_table."""
    import logging

    log = logging.getLogger(__name__)
    if verbose:
        log.info("Thread building started for %s messages", len(df))
    df = df.copy()
    df["date_utc"] = pd.to_datetime(df["date_utc"], errors="coerce", utc=True)
    name_to_email = collect_name_to_email(df)
    links = explode_participant_links(df, name_to_email)
    unique_emails = links["email"].unique()
    canonical_map = build_canonical_map(unique_emails)
    participants_df = build_participants(
        links,
        canonical_map,
        participant_id_start=participant_id_start,
    )
    mp_df = build_message_participants(links, participants_df, canonical_map)
    threads_df = build_threads(df, mp_df)
    if output_dir:
        log.warning(
            "output_dir=%s ignored: relational tables are loaded via ingest.db_load, not CSV export",
            output_dir,
        )
    if verbose:
        verify_results(df, threads_df, participants_df, mp_df, before_df=None)
        log.info(
            "Thread building completed: threads=%s participants=%s links=%s",
            len(threads_df),
            len(participants_df),
            len(mp_df),
        )
    return threads_df, participants_df, mp_df
