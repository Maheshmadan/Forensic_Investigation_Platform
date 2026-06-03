from __future__ import annotations

import hashlib
import itertools
import json
import os
import re
import sys
import unicodedata
from datetime import datetime, timezone
from difflib import SequenceMatcher
from typing import Any
from email.utils import getaddresses

import pandas as pd

OUTPUT_COLUMNS = [
    "message_id",
    "source_message_id",
    "thread_id",
    "parent_message_id",
    "forward_depth",
    "date_utc",
    "from_email",
    "to_email",
    "cc",
    "bcc",
    "subject",
    "sender_name",
    "receiver_names",
    "owner",
    "clean_body",
    "thread_body",
    "raw_body_combined",
    "raw_data",
    "folder_path",
    "email_type",
    "has_attachment",
    "attachment_count",
    "duplicate_flag",
    "near_duplicate_flag",
    "parse_failure",
]


def normalize_whitespace(text: str) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalize_subject(subject: str | None) -> str:
    if not subject:
        return ""
    return normalize_whitespace(subject)


def normalize_date_utc(value: str | None) -> str:
    if not value:
        return ""
    parsed = pd.to_datetime(value, errors="coerce", utc=True)
    if pd.isna(parsed):
        return ""
    return parsed.to_pydatetime().astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def normalize_email_address(address: str | None) -> str:
    if not address:
        return ""
    address = str(address).strip().lower()
    match = re.search(r"<([^>]+)>", address)
    if match:
        return match.group(1).strip().lower()
    return address.lower()


def normalize_address_list(value: str | list | None) -> list[str]:
    if not value:
        return []
    raw_values = value if isinstance(value, list) else [str(value)]
    parsed = getaddresses([", ".join(str(item) for item in raw_values if item)])
    addresses = []
    seen = set()
    for name, addr in parsed:
        normalized = normalize_email_address(addr or name)
        if normalized and normalized not in seen:
            addresses.append(normalized)
            seen.add(normalized)
    return addresses


def parse_display_name(raw: str | None) -> str:
    if not raw or not isinstance(raw, str):
        return ""
    raw = raw.strip()

    m = re.match(r'^"([^"]+)"\s*<', raw)
    if m:
        return m.group(1).strip()

    m = re.match(r'^([^<]+)<[^>]+>', raw)
    if m:
        name = m.group(1).strip().rstrip(",").strip()
        if name:
            return name

    m = re.match(r'^<([^>]+)>', raw)
    if m:
        content = m.group(1)
        if "@" in content:
            local = content.split("@")[0]
            return " ".join(p.capitalize() for p in re.split(r"[._]", local) if p)
        return content

    if "@" in raw and not re.search(r"\s", raw):
        local = raw.split("@")[0]
        return " ".join(p.capitalize() for p in re.split(r"[._]", local) if p)

    return raw


def extract_sender_name(x_from: str | None, sender: str | None) -> str:
    src = x_from if (x_from and isinstance(x_from, str) and x_from.strip()) else (sender or "")
    return parse_display_name(src)


def extract_receiver_names(x_to: str | None, to_field: str | list | None) -> str:
    raw = x_to if (x_to and isinstance(x_to, str) and x_to.strip()) else ""
    
    if not raw:
        if isinstance(to_field, list):
            names = []
            for item in to_field:
                if isinstance(item, str):
                    names.append(parse_display_name(item))
                else:
                    names.append(str(item))
            return ", ".join(n for n in names if n)
        elif isinstance(to_field, str):
            raw = to_field
        elif to_field:
            raw = str(to_field)
    
    if not raw:
        return ""

    if "<" in raw:
        parts = re.split(r">\s*,\s*", raw)
        names = []
        for i, part in enumerate(parts):
            part = part.strip()
            if i < len(parts) - 1:
                part += ">"
            names.append(parse_display_name(part))
        return ", ".join(n for n in names if n)
    else:
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        return ", ".join(parse_display_name(p) for p in parts)


def extract_owner(x_origin: str | None, x_folder: str | None, mailbox: str | None) -> str:
    if x_origin and isinstance(x_origin, str) and x_origin.strip():
        return x_origin.strip()
    
    if x_folder and isinstance(x_folder, str):
        parts = x_folder.split("\\")
        for part in parts:
            part = part.strip()
            if part and "_" in part:
                name_match = re.match(r"([A-Za-z]+-[A-Z])", part)
                if name_match:
                    return name_match.group(1)
                return part.replace("_", "-").replace(" ", "-")
    
    if mailbox:
        return mailbox
    return ""


def clean_message_id(raw: str | None) -> str:
    if not raw or not isinstance(raw, str):
        return ""
    cleaned = raw.strip().strip('"').strip("'")
    if cleaned and not cleaned.startswith("<") and not cleaned.endswith(">") and "#" not in cleaned:
        return f"<{cleaned}>"
    return cleaned


def make_thread_key(subject: str | None) -> str:
    if not subject:
        return ""
    normalized = normalize_subject(subject).lower()
    while True:
        stripped = re.sub(
            r"^(re|fw|fwd|aw|wg|sv|vs|antw|tr|ref)\s*(\[\d+\])?\s*[:>]\s*",
            "",
            normalized,
            flags=re.IGNORECASE,
        )
        if stripped == normalized:
            break
        normalized = stripped
    normalized = re.sub(r"\s+", " ", normalized).strip()
    normalized = re.sub(r"[^a-z0-9 ]", "", normalized)
    return normalized


# Subjects that appear on thousands of unrelated Enron mails when only normalized by subject.
GENERIC_THREAD_KEYS = frozenset({
    "",
    "congratulations",
    "thanks",
    "thank you",
    "meeting",
    "lunch",
    "update",
    "report",
    "reminder",
    "hello",
    "hi",
    "fyi",
    "follow up",
    "no subject",
    "re",
    "fw",
    "fwd",
})


def participant_set(rec: dict) -> set[str]:
    """Normalized sender + all recipients for overlap checks."""
    emails: set[str] = set()
    sender = normalize_email_address(rec.get("from_email") or rec.get("sender") or "")
    if sender:
        emails.add(sender)
    for field in ("to_email", "to", "cc", "bcc"):
        value = rec.get(field)
        if isinstance(value, list):
            for item in value:
                addr = normalize_email_address(str(item))
                if addr:
                    emails.add(addr)
        elif value:
            addr = normalize_email_address(str(value))
            if addr:
                emails.add(addr)
    return emails


def participants_overlap(left: dict, right: dict) -> bool:
    """True when two messages share at least one participant email."""
    a = participant_set(left)
    b = participant_set(right)
    if not a or not b:
        return False
    return bool(a & b)


def is_generic_thread_key(thread_key: str) -> bool:
    """Subjects too broad to thread by subject line alone."""
    if not thread_key:
        return True
    if thread_key in GENERIC_THREAD_KEYS:
        return True
    return len(thread_key.split()) <= 2


# Repeated operational / blast subjects that must not form company-wide mega-threads.
HIGH_VOLUME_SUBJECT_PHRASES = (
    "schedule crawler",
    "hourahead",
    "failure",
    "alert",
    "notification",
    "outage",
    "error",
    "reminder",
    "daily report",
    "breaking news",
    "industry news",
    "execution report",
    "security bulletin",
    "organizational change",
    "newsletter",
    "mailing list",
)

AUTOMATED_SENDER_MARKERS = (
    "mailbot",
    "newsletter",
    "alerts-",
    "noreply",
    "no-reply",
    "donotreply",
    "mailer-daemon",
    "postmaster",
    "notification",
    "automated",
)

MAX_THREAD_CHAIN_GAP_DAYS = 45
MAX_THREAD_GROUP_SIZE = 20

MAX_FORWARD_CHAIN_LAYERS = 12

def needs_tight_conversation_bucket(subject_key: str) -> bool:
    if is_generic_thread_key(subject_key):
        return True
    return any(phrase in subject_key for phrase in HIGH_VOLUME_SUBJECT_PHRASES)


def _record_owner(rec: dict) -> str:
    owner = rec.get("owner") or ""
    if owner:
        return str(owner).strip()
    return extract_owner(rec.get("x_origin"), rec.get("x_folder"), rec.get("mailbox")) or "unknown"


def _parse_date_utc(value: str | None) -> datetime | None:
    if not value:
        return None
    parsed = pd.to_datetime(value, errors="coerce", utc=True)
    if pd.isna(parsed):
        return None
    return parsed.to_pydatetime()


def _days_between(left: str | None, right: str | None) -> float | None:
    a = _parse_date_utc(left)
    b = _parse_date_utc(right)
    if not a or not b:
        return None
    return abs((b - a).total_seconds()) / 86400.0


def _fortnight_bucket(date_raw: str) -> str:
    parsed = _parse_date_utc(date_raw)
    if not parsed:
        return "unknown"
    ordinal = parsed.date().toordinal()
    return str(ordinal // 14)


def _day_bucket(date_raw: str) -> str:
    return str(date_raw)[:10] if date_raw else "unknown"


def _time_bucket_for_subject(subject_key: str, date_raw: str) -> str:
    if needs_tight_conversation_bucket(subject_key):
        return _day_bucket(date_raw)
    return _fortnight_bucket(date_raw)


def is_automated_broadcast(rec: dict) -> bool:
    subject_key = make_thread_key(rec.get("subject"))
    if needs_tight_conversation_bucket(subject_key):
        return True

    sender = normalize_email_address(rec.get("from_email") or rec.get("sender") or "")
    if sender and any(marker in sender for marker in AUTOMATED_SENDER_MARKERS):
        return True

    email_type = rec.get("email_type") or ""
    if email_type == "original" and subject_key:
        broadcast_phrases = (
            "presents free",
            "orientation",
            "bulletin",
            "digest",
            "daily news",
            "weekly report",
            "unsubscribe",
        )
        if any(phrase in subject_key for phrase in broadcast_phrases):
            return True

    return False


def subjects_related(left_key: str, right_key: str) -> bool:
    if not left_key or not right_key:
        return left_key == right_key
    if left_key == right_key:
        return True
    shorter, longer = sorted((left_key, right_key), key=len)
    return longer.startswith(shorter + " ") or longer == shorter


def messages_can_chain(previous: dict, current: dict) -> bool:
    if not participants_overlap(previous, current):
        return False

    gap = _days_between(previous.get("date_utc"), current.get("date_utc"))
    if gap is not None and gap > MAX_THREAD_CHAIN_GAP_DAYS:
        return False

    prev_key = make_thread_key(previous.get("subject"))
    curr_key = make_thread_key(current.get("subject"))
    if not subjects_related(prev_key, curr_key):
        return False

    prev_type = previous.get("email_type") or ""
    curr_type = current.get("email_type") or ""
    prev_from = normalize_email_address(previous.get("from_email") or previous.get("sender") or "")
    curr_from = normalize_email_address(current.get("from_email") or current.get("sender") or "")

    if curr_type in {"reply", "forward+reply"} or prev_type in {"reply", "forward+reply"}:
        if prev_from and curr_from and prev_from != curr_from:
            prev_sid = clean_message_id(previous.get("source_message_id"))
            curr_sid = clean_message_id(current.get("source_message_id"))
            if not prev_sid or prev_sid != curr_sid:
                return False
        return True

    if prev_from and curr_from and prev_from != curr_from:
        return False
    if gap is not None and gap > 14:
        return False

    prev_sid = clean_message_id(previous.get("source_message_id"))
    curr_sid = clean_message_id(current.get("source_message_id"))
    if prev_sid and curr_sid and prev_sid == curr_sid:
        return True

    return gap is not None and gap <= 1


def conversation_group_key(rec: dict) -> str:
    subject_key = make_thread_key(rec.get("subject"))
    owner = _record_owner(rec)
    sid = clean_message_id(rec.get("source_message_id")) or ""

    if is_automated_broadcast(rec):
        if sid:
            return f"auto#{owner}#{sid}"
        date_raw = rec.get("date_utc") or rec.get("date") or ""
        folder = rec.get("folder_path") or rec.get("original_path") or ""
        return f"auto#{owner}#{subject_key}#{_day_bucket(date_raw)}#{folder}"

    parts = sorted(participant_set(rec))
    digest = hashlib.md5("|".join(parts).encode("utf-8")).hexdigest()[:10] if parts else "noparty"
    date_raw = rec.get("date_utc") or rec.get("date") or ""
    bucket = _time_bucket_for_subject(subject_key, date_raw)
    return f"{subject_key}#{owner}#{digest}#{bucket}"


def _split_thread_group_by_chain_evidence(group: list[dict]) -> list[list[dict]]:
    if len(group) <= 1:
        return [group]

    sorted_group = sorted(group, key=_record_chronology_key)
    subchains: list[list[dict]] = []
    current: list[dict] = [sorted_group[0]]

    for rec in sorted_group[1:]:
        if messages_can_chain(current[-1], rec):
            current.append(rec)
        else:
            subchains.append(current)
            current = [rec]
        if len(current) >= MAX_THREAD_GROUP_SIZE:
            subchains.append(current)
            current = [rec]

    if current:
        subchains.append(current)
    return subchains


def _has_meaningful_body(rec: dict) -> bool:
    body = rec.get("clean_body") or rec.get("body_clean") or ""
    return bool(str(body).strip())


def _record_chronology_key(rec: dict) -> tuple:
    return (
        rec.get("date_utc") or rec.get("date") or "",
        rec.get("folder_path") or rec.get("original_path") or "",
        rec.get("source_message_id") or "",
    )


def generate_message_id(counter: itertools.count) -> str:
    """Generate sequential message ID: MSG0001, MSG0002, etc."""
    return f"MSG{next(counter):04d}"


def generate_thread_id(counter: itertools.count) -> str:
    """Generate thread ID: THR0001, THR0002, etc."""
    return f"THR{next(counter):04d}"



BODY_DELIMITER_PATTERN = re.compile(
    r"^\s*-{3,}\s*(forwarded by|forwarded message|original message).*$"
    r"|^\s*={3,}\s*(forwarded message|original message).*$"
    r"|^\s*begin forwarded message\s*$"
    r"|^\s*on .+ wrote:\s*$"
    r"|^\s*>+",
    re.IGNORECASE | re.MULTILINE,
)

SUBJECT_FORWARD_PATTERN = re.compile(r"^(fw|fwd|tr|wg)\s*(\[\d+\])?\s*[:>]", re.IGNORECASE)
SUBJECT_REPLY_PATTERN = re.compile(r"^(re|aw|antw|sv|vs)\s*(\[\d+\])?\s*[:>]", re.IGNORECASE)


def compact_clean_body(text: str | None) -> str:
    """Collapse newlines, tabs, and repeated spaces to single spaces between words."""
    if not text or not isinstance(text, str):
        return ""
    return " ".join(text.split())


def clean_body(body: str, compact: bool = False) -> str:
    if not isinstance(body, str) or not body.strip():
        return ""

    text = normalize_whitespace(body)
    delimiter = BODY_DELIMITER_PATTERN.search(text)
    if delimiter:
        text = text[:delimiter.start()]

    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            lines.append("")
            continue
        if stripped.startswith(">"):
            break
        lines.append(stripped)

    final_text = "\n".join(lines).strip()

    if compact:
        return compact_clean_body(final_text)

    return final_text


def classify_email_type(subject: str | None, body: str | None, fallback: str | None = None) -> str:
    if fallback in {"original", "reply", "forward", "forward+reply"}:
        return fallback
    subject = subject or ""
    body = body or ""
    is_forward = bool(SUBJECT_FORWARD_PATTERN.match(subject)) or bool(
        re.search(r"forwarded message|forwarded by|original message|begin forwarded message", body, re.IGNORECASE)
    )
    is_reply = bool(SUBJECT_REPLY_PATTERN.match(subject))
    if is_forward and is_reply:
        return "forward+reply"
    if is_forward:
        return "forward"
    if is_reply:
        return "reply"
    return "original"




def compute_body_hash(body: str) -> str:
    normalized = normalize_whitespace(body) if body else ""
    return hashlib.md5(normalized.encode("utf-8")).hexdigest()


def _dedupe_receivers(record: dict) -> tuple:
    values = []
    for key in ("to_email", "to", "cc", "bcc"):
        value = record.get(key)
        if isinstance(value, list):
            values.extend(value)
        elif value:
            values.append(value)
    return tuple(sorted(normalize_email_address(str(v)) for v in values if v))


def check_exact_duplicate(record: dict, seen: dict) -> tuple[bool, str | None]:
    message_id = record.get("message_id") or ""
    if message_id:
        key = ("mid", message_id)
    else:
        date = record.get("date_utc") or record.get("date") or ""
        subject = make_thread_key(record.get("subject"))
        from_email = normalize_email_address(record.get("from_email") or record.get("sender") or "")
        to_tuple = _dedupe_receivers(record)
        body = record.get("clean_body") or record.get("body_clean") or ""
        body_hash = compute_body_hash(body)
        key = (
            date,
            subject,
            from_email,
            to_tuple,
            body_hash,
            record.get("forward_depth") or 1,
            record.get("folder_path") or "",
        )

    if key in seen:
        return True, seen[key]
    else:
        seen[key] = record.get("message_id") or record.get("source_message_id", "")
        return False, None


def check_near_duplicate(record: dict, candidates: list[dict], threshold: float = 0.85) -> tuple[bool, str | None]:
    subject = make_thread_key(record.get("subject"))
    from_email = normalize_email_address(record.get("from_email") or record.get("sender") or "")
    to_tuple = _dedupe_receivers(record)
    body = record.get("clean_body") or record.get("body_clean") or ""
    date = record.get("date_utc") or record.get("date") or ""

    for candidate in candidates:
        if candidate.get("message_id") == record.get("message_id"):
            continue

        match_count = 0
        
        cand_subject = make_thread_key(candidate.get("subject"))
        cand_from = normalize_email_address(candidate.get("from_email") or candidate.get("sender") or "")
        cand_to_tuple = _dedupe_receivers(candidate)
        cand_body = candidate.get("clean_body") or candidate.get("body_clean") or ""
        cand_date = candidate.get("date_utc") or candidate.get("date") or ""

        if subject == cand_subject:
            match_count += 1
        if from_email == cand_from:
            match_count += 1
        if to_tuple == cand_to_tuple:
            match_count += 1
        if date == cand_date:
            match_count += 1

        if body and cand_body:
            try:
                similarity = SequenceMatcher(None, body, cand_body).ratio()
                if similarity >= threshold:
                    match_count += 1
            except Exception:
                pass

        if match_count >= 4:
            return True, candidate.get("message_id")

    return False, None




def _is_forward_chain_member(rec: dict) -> bool:
    depth = rec.get("forward_depth") or 1
    return depth > 1 or bool(rec.get("thread_body"))


def assign_thread_relationships(records: list[dict]) -> list[dict]:
    msg_counter = itertools.count(1)
    thread_counter = itertools.count(1)

    by_source: dict[str, list[dict]] = {}
    for rec in records:
        sid = rec.get("source_message_id")
        if sid and _is_forward_chain_member(rec):
            by_source.setdefault(sid, []).append(rec)

    chain_source_ids = {
        sid
        for sid, group in by_source.items()
        if len(group) > 1 or any((r.get("forward_depth") or 1) > 1 for r in group)
    }

    chain_member_ids: dict[str, set[int]] = {
        sid: {id(r) for r in group} for sid, group in by_source.items()
    }
    for rec in records:
        sid = rec.get("source_message_id")
        if sid and sid in chain_source_ids and id(rec) not in chain_member_ids.get(sid, set()):
            by_source.setdefault(sid, []).append(rec)
            chain_member_ids.setdefault(sid, set()).add(id(rec))

    seen_chain_ids: set[int] = set()
    results: list[dict] = []

    def _prune_forward_chain(group: list[dict]) -> list[dict]:
        """Keep forward layers that carry content; always retain shallowest layer."""
        if len(group) <= MAX_FORWARD_CHAIN_LAYERS:
            return group
        sorted_group = sorted(group, key=lambda r: (r.get("forward_depth") or 1, r.get("date_utc") or ""))
        shallowest = min(sorted_group, key=lambda r: r.get("forward_depth") or 1)
        meaningful = [r for r in sorted_group if _has_meaningful_body(r)]
        if shallowest not in meaningful:
            meaningful.insert(0, shallowest)
        meaningful.sort(key=lambda r: (r.get("forward_depth") or 1, r.get("date_utc") or ""))
        return meaningful[:MAX_FORWARD_CHAIN_LAYERS]

    for sid in chain_source_ids:
        sorted_group = _prune_forward_chain(
            sorted(
                by_source[sid],
                key=lambda r: (r.get("forward_depth") or 1, r.get("date_utc") or ""),
            )
        )
        thread_id = generate_thread_id(thread_counter)

        previous_message_id = None
        for rec in sorted_group:
            rec["message_id"] = generate_message_id(msg_counter)
            rec["thread_id"] = thread_id
            depth = rec.get("forward_depth") or 1
            rec["parent_message_id"] = previous_message_id if depth > 1 else None
            previous_message_id = rec["message_id"]
            results.append(rec)
            seen_chain_ids.add(id(rec))

    remaining = [r for r in records if id(r) not in seen_chain_ids]
    thread_groups: dict[str, list[dict]] = {}
    for rec in remaining:
        key = (
            rec.get("_thread_group_key")
            or conversation_group_key(rec)
            or rec.get("source_message_id")
        )
        if not key:
            key = rec.get("folder_path") or f"orphan_{id(rec)}"
        thread_groups.setdefault(key, []).append(rec)

    for group in thread_groups.values():
        subchains = _split_thread_group_by_chain_evidence(group)
        for sorted_group in subchains:
            thread_id = generate_thread_id(thread_counter)

            for i, rec in enumerate(sorted_group):
                rec["message_id"] = generate_message_id(msg_counter)
                rec["thread_id"] = thread_id

                parent_id = None
                if i > 0 and messages_can_chain(sorted_group[i - 1], rec):
                    parent_id = sorted_group[i - 1]["message_id"]

                rec["parent_message_id"] = parent_id
                results.append(rec)

    return results


def validate_thread_chains(records: list[dict]) -> dict[str, Any]:
    by_thread: dict[str, list[dict]] = {}
    for rec in records:
        tid = rec.get("thread_id")
        if tid:
            by_thread.setdefault(tid, []).append(rec)

    broken_threads: list[dict[str, Any]] = []
    total_orphan_parents = 0
    total_date_violations = 0
    total_multi_component = 0

    for tid, rows in by_thread.items():
        if len(rows) < 2:
            continue
        id_set = {r["message_id"] for r in rows if r.get("message_id")}
        id_to_date = {r["message_id"]: r.get("date_utc") or "" for r in rows}
        children: dict[str, list[str]] = {}
        for r in rows:
            p = r.get("parent_message_id")
            if p and p in id_set:
                children.setdefault(p, []).append(r["message_id"])

        orphan_parents = 0
        date_violations = 0
        for r in rows:
            p = r.get("parent_message_id")
            if p and p not in id_set:
                orphan_parents += 1
            depth = r.get("forward_depth") or 1
            if (
                depth == 1
                and p
                and p in id_to_date
                and (id_to_date[p] or "") > (r.get("date_utc") or "")
            ):
                date_violations += 1

        roots = [r["message_id"] for r in rows if not r.get("parent_message_id") or r["parent_message_id"] not in id_set]
        visited: set[str] = set()
        components = 0
        for root in roots:
            if root in visited:
                continue
            components += 1
            stack = [root]
            while stack:
                n = stack.pop()
                if n in visited:
                    continue
                visited.add(n)
                stack.extend(children.get(n, []))

        issues = orphan_parents + date_violations + max(0, components - 1)
        if issues:
            total_orphan_parents += orphan_parents
            total_date_violations += date_violations
            if components > 1:
                total_multi_component += 1
            if len(broken_threads) < 10:
                broken_threads.append({
                    "thread_id": tid,
                    "size": len(rows),
                    "components": components,
                    "orphan_parents": orphan_parents,
                    "date_violations": date_violations,
                })

    return {
        "thread_count": len(by_thread),
        "broken_thread_count": len(broken_threads),
        "orphan_parent_refs": total_orphan_parents,
        "date_violations": total_date_violations,
        "multi_component_threads": total_multi_component,
        "broken_examples": broken_threads,
    }

def map_extraction_to_schema(record: dict) -> dict:
    source_message_id = clean_message_id(record.get("source_message_id"))
    date_utc = normalize_date_utc(record.get("date_utc") or record.get("date"))

    sender = record.get("from_email") or record.get("sender") or ""
    sender_email = normalize_email_address(sender)

    to_field = record.get("to_email") or record.get("to") or []
    cc_field = record.get("cc")
    bcc_field = record.get("bcc")

    subject = normalize_subject(record.get("subject"))
    x_from = record.get("x_from")
    x_to = record.get("x_to")
    x_folder = record.get("x_folder")
    x_origin = record.get("x_origin")
    mailbox = record.get("mailbox")

    raw_body_combined = record.get("raw_body_combined") or record.get("raw_body") or ""
    body_clean = record.get("clean_body") or record.get("body_clean") or ""
    thread_body = record.get("thread_body") or ""

    original_path = record.get("original_path") or record.get("folder_path") or ""
    raw_data = record.get("raw_data") or ""

    try:
        forward_depth = int(record.get("forward_depth") or 1)
    except (TypeError, ValueError):
        forward_depth = 1

    to_email = normalize_address_list(to_field) if isinstance(to_field, (list, str)) else to_field
    if not isinstance(to_email, list):
        to_email = []

    cc = normalize_address_list(cc_field) if cc_field else []
    bcc = normalize_address_list(bcc_field) if bcc_field else []

    sender_name = extract_sender_name(x_from, sender)
    receiver_names = extract_receiver_names(x_to, to_field)
    owner = extract_owner(x_origin, x_folder, mailbox)

    layer_split = forward_depth > 1 or bool(thread_body)
    if layer_split and body_clean:
        clean = compact_clean_body(body_clean)
    elif body_clean:
        clean = compact_clean_body(clean_body(body_clean, compact=False))
    else:
        clean = compact_clean_body(clean_body(raw_body_combined, compact=False))

    thread_body_norm = compact_clean_body(thread_body) if thread_body else ""

    try:
        attachment_count = int(record.get("attachment_count") or 0)
    except (TypeError, ValueError):
        attachment_count = 0
    has_attachment = bool(record.get("has_attachment")) or attachment_count > 0
    if not has_attachment and isinstance(raw_data, str):
        has_attachment = "content-type: multipart/" in raw_data.lower()

    email_type = classify_email_type(
        subject,
        raw_body_combined or body_clean,
        record.get("email_type"),
    )

    parse_failure = bool(record.get("parse_failure"))

    mapped = {
        "message_id": None,
        "source_message_id": source_message_id,
        "thread_id": None,
        "parent_message_id": None,
        "forward_depth": forward_depth,
        "date_utc": date_utc,
        "from_email": sender_email,
        "to_email": to_email,
        "cc": cc,
        "bcc": bcc,
        "subject": subject,
        "sender_name": sender_name,
        "receiver_names": receiver_names,
        "owner": owner,
        "clean_body": clean,
        "thread_body": thread_body_norm,
        "raw_body_combined": raw_body_combined,
        "raw_data": raw_data,
        "folder_path": original_path,
        "email_type": email_type,
        "has_attachment": has_attachment,
        "attachment_count": attachment_count,
        "duplicate_flag": bool(record.get("duplicate_flag")),
        "near_duplicate_flag": bool(record.get("near_duplicate_flag")),
        "parse_failure": parse_failure,
        "thread_key": make_thread_key(subject),
        "_thread_group_key": conversation_group_key(record) or source_message_id,
    }

    return mapped




def normalize_emails(
    input_path: str,
    detect_near_duplicates: bool = False,
    progress: bool = False,
) -> pd.DataFrame:
    records = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

    if not records:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    if progress:
        print(f"Loaded {len(records):,} records from {input_path}", flush=True)

    mapped_records = []
    for index, record in enumerate(records, start=1):
        mapped_records.append(map_extraction_to_schema(record))
        if progress and index % 50000 == 0:
            print(f"  mapped {index:,} / {len(records):,} ...", flush=True)

    if progress:
        print("Sorting by date ...", flush=True)

    mapped_records.sort(
        key=lambda r: (r.get("date_utc") or "", r.get("message_id") or ""),
    )

    if progress:
        print("Assigning thread relationships ...", flush=True)

    mapped_records = assign_thread_relationships(mapped_records)

    if progress:
        print("Running duplicate detection ...", flush=True)

    seen_exact: dict = {}
    near_buckets: dict[tuple, list[dict]] = {}

    for record in mapped_records:
        if record.get("duplicate_flag"):
            record["near_duplicate_flag"] = False
            continue

        is_dup, _original = check_exact_duplicate(record, seen_exact)
        record["duplicate_flag"] = is_dup
        if is_dup:
            record["near_duplicate_flag"] = False
            continue

        if detect_near_duplicates:
            bucket_key = (
                normalize_email_address(record.get("from_email") or record.get("sender") or ""),
                make_thread_key(record.get("subject")),
            )
            near_buckets.setdefault(bucket_key, []).append(record)

    if detect_near_duplicates:
        for bucket in near_buckets.values():
            candidates: list[dict] = []
            for record in bucket:
                is_near, _original = check_near_duplicate(record, candidates)
                record["near_duplicate_flag"] = is_near
                if not is_near:
                    candidates.append(record)

    df = pd.DataFrame(mapped_records)
    for column in OUTPUT_COLUMNS:
        if column not in df.columns:
            df[column] = None

    df = df[OUTPUT_COLUMNS].reset_index(drop=True)
    return df.where(pd.notna(df), None)



