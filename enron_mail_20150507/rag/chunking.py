"""Thread chunking for RAG - target 300-1000 tokens, max 4 msgs per chunk."""

from __future__ import annotations

import re
from typing import Any

# Recommended forensic RAG chunk bounds
TARGET_MIN_TOKENS = 300
TARGET_MAX_TOKENS = 1000
MAX_MSGS_PER_CHUNK = 4
SPLIT_BODY_TARGET_TOKENS = 800  # per part when splitting a huge message body

# Legacy thresholds (used to detect violations in existing embeddings)
LEGACY_MAX_TOKENS = 2000
LEGACY_MAX_MSGS = 10


def approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def format_date(dt) -> str:
    if dt is None:
        return "unknown"
    if hasattr(dt, "strftime"):
        return dt.strftime("%Y-%m-%d %H:%M")
    return str(dt)[:16]


def format_message_block(msg: dict, *, pick_body) -> str:
    sender = msg.get("sender_name") or "Unknown"
    sender_email = msg.get("sender_email") or "unknown"
    receiver = msg.get("receiver_names") or "Unknown"
    receiver_email = msg.get("receiver_emails") or "unknown"
    subject = msg.get("msg_subject") or msg.get("thread_subject") or "(no subject)"
    body = pick_body(msg.get("clean_body"), msg.get("effective_body"))

    return (
        f"From: {sender} <{sender_email}>\n"
        f"To: {receiver} <{receiver_email}>\n"
        f"Date: {format_date(msg.get('date_utc'))}\n"
        f"Subject: {subject}\n"
        f"Body:\n{body}\n"
        f"---\n"
    )


def _split_text_by_size(text: str, max_tokens: int) -> list[str]:
    max_chars = max_tokens * 4
    text = text.strip()
    if not text or approx_tokens(text) <= max_tokens:
        return [text] if text else [""]

    parts: list[str] = []
    paragraphs = re.split(r"\n\s*\n", text)
    buf = ""
    for para in paragraphs:
        candidate = f"{buf}\n\n{para}".strip() if buf else para
        if len(candidate) <= max_chars:
            buf = candidate
            continue
        if buf:
            parts.append(buf)
            buf = ""
        if len(para) <= max_chars:
            buf = para
            continue
        sentences = re.split(r"(?<=[.!?])\s+", para)
        sent_buf = ""
        for sent in sentences:
            cand = f"{sent_buf} {sent}".strip() if sent_buf else sent
            if len(cand) <= max_chars:
                sent_buf = cand
            else:
                if sent_buf:
                    parts.append(sent_buf)
                if len(sent) <= max_chars:
                    sent_buf = sent
                else:
                    for i in range(0, len(sent), max_chars):
                        parts.append(sent[i : i + max_chars])
                    sent_buf = ""
        if sent_buf:
            buf = sent_buf
    if buf:
        parts.append(buf)
    return parts or [text[:max_chars]]


def _message_units(msg: dict, thread_header: str, *, pick_body) -> list[dict]:
    """One or more embeddable units from a single message."""
    mid = msg["message_id"]
    block = format_message_block(msg, pick_body=pick_body)
    tokens = approx_tokens(block)

    if tokens <= TARGET_MAX_TOKENS:
        text = (thread_header + block) if thread_header else block
        return [{
            "message_id": mid,
            "part_index": 1,
            "part_count": 1,
            "text": text,
            "token_count": approx_tokens(text),
            "include_header": bool(thread_header),
        }]

    sender = msg.get("sender_name") or "Unknown"
    sender_email = msg.get("sender_email") or "unknown"
    receiver = msg.get("receiver_names") or "Unknown"
    receiver_email = msg.get("receiver_emails") or "unknown"
    subject = msg.get("msg_subject") or msg.get("thread_subject") or "(no subject)"
    body = pick_body(msg.get("clean_body"), msg.get("effective_body"))
    meta = (
        f"From: {sender} <{sender_email}>\n"
        f"To: {receiver} <{receiver_email}>\n"
        f"Date: {format_date(msg.get('date_utc'))}\n"
        f"Subject: {subject}\n"
        f"Body (part {{part}}/{{total}}):\n"
    )
    body_parts = _split_text_by_size(body, SPLIT_BODY_TARGET_TOKENS)
    total = len(body_parts)
    units = []
    for i, bp in enumerate(body_parts, start=1):
        meta_line = meta.format(part=i, total=total)
        text = (thread_header if i == 1 else "") + meta_line + bp + "\n---\n"
        units.append({
            "message_id": mid,
            "part_index": i,
            "part_count": total,
            "text": text,
            "token_count": approx_tokens(text),
            "include_header": i == 1,
        })
    return units


def chunk_thread_optimized(msgs: list[dict], thread_subject=None, *, pick_body) -> list[dict]:
    """Build optimized chunks for one thread (chronological order preserved)."""
    if not msgs:
        return []

    subj = thread_subject
    if not subj or str(subj).strip() in ("", "NA", "nan", "None"):
        subj = msgs[0].get("thread_subject") if msgs else "(no subject)"

    thread_header = f"Thread ID: {msgs[0]['thread_id']}\nThread Subject: {subj}\n\n"

    units: list[dict] = []
    header_used = False
    for m in msgs:
        m = dict(m)
        m["msg_subject"] = m.get("subject") or subj
        for u in _message_units(m, thread_header if not header_used else "", pick_body=pick_body):
            if u.get("include_header"):
                header_used = True
            units.append(u)

    packed: list[dict] = []
    current_units: list[dict] = []
    current_msgs: set[int] = set()
    current_tokens = 0

    def flush():
        nonlocal current_units, current_msgs, current_tokens
        if not current_units:
            return
        text = "".join(u["text"] for u in current_units)
        packed.append({
            "chunk_index": len(packed) + 1,
            "message_ids": sorted(current_msgs),
            "chunk_text": text,
            "token_count": approx_tokens(text),
        })
        current_units = []
        current_msgs = set()
        current_tokens = 0

    for u in units:
        u_tokens = u["token_count"]
        u_msg = u["message_id"]
        new_msgs = len(current_msgs | {u_msg})
        new_tokens = current_tokens + u_tokens

        if current_units and (
            new_tokens > TARGET_MAX_TOKENS or new_msgs > MAX_MSGS_PER_CHUNK
        ):
            flush()

        current_units.append(u)
        current_msgs.add(u_msg)
        current_tokens = sum(x["token_count"] for x in current_units)

    flush()

    merged: list[dict] = []
    i = 0
    while i < len(packed):
        ch = packed[i]
        if (
            ch["token_count"] < TARGET_MIN_TOKENS
            and i + 1 < len(packed)
            and ch["token_count"] + packed[i + 1]["token_count"] <= TARGET_MAX_TOKENS
            and len(set(ch["message_ids"]) | set(packed[i + 1]["message_ids"])) <= MAX_MSGS_PER_CHUNK
        ):
            nxt = packed[i + 1]
            combined_text = ch["chunk_text"] + nxt["chunk_text"]
            merged.append({
                "chunk_index": 0,
                "message_ids": sorted(set(ch["message_ids"]) | set(nxt["message_ids"])),
                "chunk_text": combined_text,
                "token_count": approx_tokens(combined_text),
            })
            i += 2
        else:
            merged.append(ch)
            i += 1

    for idx, ch in enumerate(merged, start=1):
        ch["chunk_index"] = idx
    return merged


def existing_chunk_violations(row: dict) -> list[str]:
    """Return violation reasons for a stored embedding row."""
    reasons: list[str] = []
    tok = int(row.get("token_count") or approx_tokens(str(row.get("chunk_text") or "")))
    msg_ids = row.get("message_ids_in_chunk") or []
    n_msg = len(msg_ids)
    if tok > TARGET_MAX_TOKENS:
        reasons.append(f"tokens={tok}>{TARGET_MAX_TOKENS}")
    if n_msg > MAX_MSGS_PER_CHUNK:
        reasons.append(f"messages={n_msg}>{MAX_MSGS_PER_CHUNK}")
    if tok > LEGACY_MAX_TOKENS:
        reasons.append(f"legacy_oversize={tok}")
    if n_msg > LEGACY_MAX_MSGS:
        reasons.append(f"legacy_msg_count={n_msg}")
    return reasons


def chunks_fingerprint(chunks: list[dict], *, key_message_ids: str = "message_ids") -> tuple:
    """Comparable signature for current vs optimal chunk layouts."""
    sig = []
    for ch in sorted(chunks, key=lambda c: c.get("chunk_index", 0)):
        ids = tuple(sorted(ch.get(key_message_ids) or ch.get("message_ids_in_chunk") or []))
        tok = int(ch.get("token_count") or 0)
        sig.append((ids, tok // 100))
    return tuple(sig)


def thread_needs_optimization(existing_rows: list[dict], optimal: list[dict]) -> tuple[bool, list[str]]:
    """Decide if a thread's stored chunks should be replaced."""
    reasons: list[str] = []
    for row in existing_rows:
        reasons.extend(existing_chunk_violations(row))

    if chunks_fingerprint(existing_rows, key_message_ids="message_ids_in_chunk") != chunks_fingerprint(
        optimal, key_message_ids="message_ids"
    ):
        reasons.append("layout_differs_from_optimal")

    if len(existing_rows) > 1:
        for row in existing_rows:
            tok = int(row.get("token_count") or 0)
            if tok < TARGET_MIN_TOKENS:
                reasons.append(f"undersized_chunk={tok}")

    return (len(reasons) > 0, sorted(set(reasons)))
