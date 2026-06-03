import hashlib
import json
import os
import quopri
import re
import unicodedata
from collections import defaultdict
from datetime import datetime, timezone
from email import message_from_bytes, policy
from email.utils import getaddresses, parsedate_to_datetime
from difflib import SequenceMatcher
from typing import Optional
from bs4 import BeautifulSoup
from tqdm import tqdm

try:
    from dateutil import parser as dateutil_parser
except Exception:
    dateutil_parser = None


DEFAULT_ALLOWED_TOP_FOLDERS = {
    "inbox":              "inbox",
    "sent":               "sent",
    "sent_items":         "sent",
    "discussion_threads": "discussion",
    "all_documents":      "all_documents",
    "deleted_items":      "deleted",
    "notes_inbox":        "notes",
    "contacts":           "contacts",
    "_sent_mail":         "sent",
    "straw":              "straw",
}

_NUMBERED_MAILDIR_ENTRY = re.compile(r"^\d+\.?$")




def win_path(path: str) -> str:
    """Prepend the Windows long-path prefix so paths >260 chars work."""
    if path.startswith("\\\\?\\"):
        return path
    basename = os.path.basename(path)
    dirname = os.path.dirname(path)
    if dirname:
        if not os.path.isabs(dirname):
            dirname = os.path.join(os.getcwd(), dirname)
        dirname = os.path.abspath(dirname)
        full = os.path.join(dirname, basename)
    else:
        full = os.path.join(os.getcwd(), basename)
    return "\\\\?\\" + full


def scrub_bad_unicode(value):
    if isinstance(value, str):
        return value.encode("utf-8", errors="replace").decode("utf-8")
    if isinstance(value, list):
        return [scrub_bad_unicode(item) for item in value]
    if isinstance(value, dict):
        return {scrub_bad_unicode(k): scrub_bad_unicode(v) for k, v in value.items()}
    return value


def compact_clean_body(text: str) -> str:
    if not text:
        return ""
    return " ".join(str(text).split())


def normalize_text(text: str) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"\n\s*[-=_*]{3,}\s*$", "", text)
    return text.strip()


def normalize_body_for_parsing(text: str) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    return text.strip()


def html_to_text(html: str) -> str:
    if not html:
        return ""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    return soup.get_text(separator="\n")


def decode_bytes(payload: bytes, charset: Optional[str]) -> tuple[str, bool]:
    charsets = [charset, "utf-8", "cp1252", "latin-1"]
    used_fallback = False
    for item in charsets:
        if not item:
            continue
        try:
            return payload.decode(item, errors="replace"), used_fallback
        except Exception:
            used_fallback = True
    return payload.decode("utf-8", errors="replace"), True


# ===========================================================================
# SECTION 2 — Message parsing
# ===========================================================================

def parse_message(filepath: str):
    safe_path = win_path(filepath)
    with open(safe_path, "rb") as fh:
        raw_bytes = fh.read()

    warnings = []
    try:
        msg = message_from_bytes(raw_bytes, policy=policy.default)
        parser_name = "default"
    except Exception:
        try:
            msg = message_from_bytes(raw_bytes, policy=policy.compat32)
            parser_name = "compat32"
            warnings.append("compat32_parser")
        except Exception:
            text = raw_bytes.decode("utf-8", errors="replace")
            msg = message_from_bytes(text.encode("utf-8"), policy=policy.default)
            parser_name = "utf8_rebuild"
            warnings.append("utf8_rebuild_parser")

    return msg, raw_bytes, parser_name, warnings


def safe_get_header(msg, name: str) -> str:
    raw_values = []
    if hasattr(msg, "raw_items"):
        header_items = msg.raw_items()
    else:
        header_items = getattr(msg, "_headers", [])
    for header_name, header_value in header_items:
        if str(header_name).lower() == name.lower():
            raw_values.append(normalize_text(header_value))
    if raw_values:
        return ", ".join(item for item in raw_values if item)
    try:
        value = msg.get(name, "")
        return "" if value is None else normalize_text(str(value))
    except Exception:
        return ""


def parse_date(date_raw: str) -> tuple[Optional[str], bool]:
    if not date_raw:
        return None, False
    tzinfos = {
        "UTC": 0, "GMT": 0,
        "PST": -8 * 3600, "PDT": -7 * 3600,
        "MST": -7 * 3600, "MDT": -6 * 3600,
        "CST": -6 * 3600, "CDT": -5 * 3600,
        "EST": -5 * 3600, "EDT": -4 * 3600,
    }
    try:
        parsed = parsedate_to_datetime(date_raw)
        if parsed is None:
            raise ValueError("parsedate_to_datetime returned None")
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc).isoformat(), False
    except Exception:
        pass
    if dateutil_parser is not None:
        try:
            parsed = dateutil_parser.parse(date_raw, tzinfos=tzinfos, fuzzy=True)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed.astimezone(timezone.utc).isoformat(), False
        except Exception:
            pass
    return None, True


def parse_inner_date(date_raw: str) -> Optional[str]:
    parsed, bad = parse_date(date_raw)
    return None if bad else parsed


def normalize_email_address(address: str) -> str:
    if not address:
        return ""
    address = re.sub(r"\s+", " ", address.strip())
    match = re.search(r"<([^>]+)>", address)
    if match:
        return match.group(1).strip().lower()
    return address.lower()


def normalize_address_list(value: str) -> list[str]:
    if not value:
        return []
    parsed = getaddresses([value])
    addresses = []
    for name, addr in parsed:
        item = addr or name
        item = normalize_email_address(item)
        if item:
            addresses.append(item)
    return addresses


def extract_display_name(value: str) -> str:
    if not value:
        return ""
    parsed = getaddresses([value])
    names = []
    for name, addr in parsed:
        if name:
            names.append(name.strip().strip('"'))
        elif addr:
            names.append(" ".join(part.capitalize() for part in re.split(r"[._]", addr.split("@")[0]) if part))
    if names:
        return ", ".join(names)
    value = re.sub(r"@(?:ECT|ENRON|ect|enron)\b", "", value)
    value = re.sub(r"/[A-Z0-9_/]+", "", value, flags=re.IGNORECASE)
    return normalize_text(value)


def normalize_message_id(message_id: str) -> str:
    if not message_id:
        return ""
    return normalize_text(message_id).strip().lower()


def make_thread_key(subject: str) -> str:
    """
    Derive a normalised, prefix-stripped key used to bucket emails into
    subject-based threads when header chains are unavailable.
    """
    if not subject:
        return ""
    normalized = normalize_text(subject).lower()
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


def is_generic_thread_key(thread_key: str) -> bool:
    if not thread_key:
        return True
    if thread_key in GENERIC_THREAD_KEYS:
        return True
    return len(thread_key.split()) <= 2


def conversation_group_key(rec: dict) -> str:
    subject_key = make_thread_key(rec.get("subject") or "")
    if not is_generic_thread_key(subject_key):
        return subject_key
    participants = sorted(_participant_tokens(rec))
    if not participants:
        return subject_key
    digest = hashlib.md5("|".join(participants).encode("utf-8")).hexdigest()[:12]
    return f"{subject_key}#{digest}"


def parse_references(references_raw: str) -> list[str]:
    if not references_raw:
        return []
    ids = re.findall(r"<([^>]+)>", references_raw)
    if not ids:
        ids = references_raw.split()
    return [mid.strip().lower() for mid in ids if mid.strip()]


def extract_body(msg) -> tuple[str, list[str]]:
    text_parts, html_parts, warnings = [], [], []

    parts = msg.walk() if msg.is_multipart() else [msg]
    for part in parts:
        if part.is_multipart():
            continue
        if part.get_content_disposition() == "attachment":
            continue

        payload = part.get_payload(decode=True)
        if payload is None:
            raw_payload = part.get_payload()
            if isinstance(raw_payload, str):
                content, used_fallback = raw_payload, False
                cte = str(part.get("Content-Transfer-Encoding", "")).lower()
                if "quoted-printable" in cte:
                    content = quopri.decodestring(content.encode("utf-8", errors="replace")).decode(
                        part.get_content_charset() or "utf-8",
                        errors="replace",
                    )
            else:
                continue
        else:
            content, used_fallback = decode_bytes(payload, part.get_content_charset())

        if used_fallback:
            warnings.append("body_charset_fallback")

        content_type = part.get_content_type()
        if content_type == "text/plain":
            text_parts.append(content)
        elif content_type == "text/html":
            html_parts.append(content)
        elif not msg.is_multipart():
            text_parts.append(content)

    if text_parts:
        return "\n\n".join(text_parts).strip(), warnings
    if html_parts:
        return html_to_text("\n\n".join(html_parts)).strip(), warnings
    return "", warnings


def extract_attachments(msg) -> list[dict]:
    attachments = []
    for part in msg.walk():
        if part.is_multipart():
            continue
        disposition = part.get_content_disposition()
        filename = part.get_filename()
        if disposition == "attachment" or filename:
            if not filename:
                filename = part.get_param("name", header="content-type")
            filename = filename or ""
            extension = os.path.splitext(filename)[1].lower()
            attachments.append({
                "filename": filename,
                "extension": extension,
                "mime_type": part.get_content_type(),
            })
    return attachments


def compute_body_hash(body: str) -> str:
    return hashlib.md5(normalize_text(body).encode("utf-8")).hexdigest()


def is_flat_numbered_mailbox(path: str | os.PathLike) -> bool:
    """
    True when the folder is a flat Enron export (message files 1., 2., ... at top level),
    e.g. C:/.../enron_mail_data/zipper-a
    """
    try:
        entries = list(os.listdir(path))
    except OSError:
        return False
    if not entries:
        return False
    numbered = sum(1 for name in entries if _NUMBERED_MAILDIR_ENTRY.match(name))
    return numbered >= max(1, len(entries) // 2)


def get_top_folder(root: str, mailbox_root: str, allowed_top_folders: dict) -> Optional[str]:
    rel_path = os.path.relpath(root, mailbox_root).replace("\\", "/")
    if rel_path == ".":
        return None
    top_name = rel_path.split("/")[0].lower()
    return allowed_top_folders.get(top_name)



_BODY_FWD = re.compile(
    r"-{3,}\s*(forwarded by|forwarded message|original message)"
    r"|begin forwarded message"
    r"|={3,}\s*(forwarded message|original message)",
    re.IGNORECASE,
)
_SUBJ_FWD = re.compile(r"^(fw|fwd|tr|wg)\s*(\[\d+\])?\s*[:>]", re.IGNORECASE)
_SUBJ_RE  = re.compile(r"^(re|aw|antw|sv|vs)\s*(\[\d+\])?\s*[:>]", re.IGNORECASE)


def detect_email_type(subject: str, body: str) -> str:
    """Return 'forward', 'reply', 'forward+reply', or 'original'."""
    is_fwd = bool(_SUBJ_FWD.match(subject or "")) or bool(_BODY_FWD.search(body or ""))
    is_re  = bool(_SUBJ_RE.match(subject or ""))
    if is_fwd and is_re:
        return "forward+reply"
    if is_fwd:
        return "forward"
    if is_re:
        return "reply"
    return "original"


def count_forward_layers(body: str) -> int:
    """Count embedded forward delimiters — each one is one nesting level."""
    return len(_BODY_FWD.findall(body or ""))


_NULLABLE_FIELDS = {"to", "cc", "bcc", "subject", "thread_key", "x_from", "x_to", "x_folder"}


def empty_to_null(value):
    """Convert blank strings / empty lists to None."""
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, list):
        return value or None
    return value


FORWARD_DELIMITERS = [
    r"^\s*-{20,}\s*Forwarded by .+? on .+?\s*-{10,}",
    r"^\s*-{5,}\s*Original Message\s*-{5,}",
    r'^\s*"?[^\n"]+"?\s+<[^>\n]+@[^>\n]+>\s+on\s+\d{2}/\d{2}/\d{4}',
    r"^\s*From:\s*.+?/(?:ENRON|ECT)@(?:enronXgate|enronxgate|Gateway)\s+on\s+\d{2}/\d{2}/\d{4}",
    r"^\s*From:\s*.+?@(?:enronXgate|enronxgate|Gateway)\s+on\s+\d{2}/\d{2}/\d{4}",
    r"^\s*On [^\n]+ wrote:",
]
QUOTE_LINE_PATTERN = re.compile(r"^\s*>+")


def parse_thread_chain(body: str) -> tuple[str, str]:
    body = normalize_body_for_parsing(body)
    if not body:
        return "", ""
    first_pos = len(body)
    for pattern in FORWARD_DELIMITERS:
        match = re.search(pattern, body, flags=re.IGNORECASE | re.DOTALL | re.MULTILINE)
        if match and match.start() < first_pos:
            first_pos = match.start()
    if first_pos < len(body):
        return body[:first_pos].strip(), body[first_pos:].strip()
    lines = [line for line in body.splitlines() if line.strip()]
    quoted = sum(1 for line in lines if QUOTE_LINE_PATTERN.match(line))
    if lines and quoted / len(lines) >= 0.70:
        return "", body
    return body, ""


def find_body_start_after_headers(block: str) -> int:
    lines = block.splitlines(keepends=True)
    header_seen = False
    last_header_end = 0
    offset = 0
    header_pattern = re.compile(r"^\s*(From|Sent|Date|To|Cc|cc|Subject):\s*", re.IGNORECASE)
    inline_sender_pattern = re.compile(r'^\s*"?.+?"?\s+<.+?@.+?>\s+on\s+\d{2}/\d{2}/\d{4}', re.IGNORECASE)
    for line in lines:
        stripped = line.strip()
        is_header = bool(header_pattern.match(line)) or bool(inline_sender_pattern.match(line))
        if is_header:
            header_seen = True
            last_header_end = offset + len(line)
        elif header_seen and (line.startswith((" ", "\t")) and stripped):
            last_header_end = offset + len(line)
        elif header_seen and not stripped:
            last_header_end = offset + len(line)
        elif header_seen:
            return offset
        offset += len(line)
    return last_header_end


def parse_inner_headers(block: str) -> tuple[dict, str]:
    headers = {}
    work = block
    if re.match(r"^\s*-{5,}", work):
        starts = []
        for pattern in (
            r"^\s*From:\s*",
            r'^\s*"?.+?"?\s+<.+?@.+?>\s+on\s+\d{2}/\d{2}/\d{4}',
        ):
            match = re.search(pattern, work, re.IGNORECASE | re.MULTILINE)
            if match:
                starts.append(match.start())
        if starts:
            work = work[min(starts):]
    lotus_from = re.search(r"^\s*From:\s+(.+?)\s{2,}(\d{2}/\d{2}/\d{4}\s+\d{1,2}:\d{2}\s+[AP]M)", work, re.IGNORECASE | re.MULTILINE)
    if lotus_from:
        headers["from"] = lotus_from.group(1).strip()
        headers["date"] = lotus_from.group(2).strip()
    else:
        outlook_from = re.search(r"^\s*From:\s*(.+)$", work, re.IGNORECASE | re.MULTILINE)
        if outlook_from:
            headers["from"] = outlook_from.group(1).strip()
        internet_from = re.search(r'^\s*("?[^"\n]+?"?\s+<[^>\n]+@[^>\n]+>)\s+on\s+(\d{2}/\d{2}/\d{4}\s+\d{1,2}:\d{2}(?::\d{2})?\s+[AP]M)', work, re.IGNORECASE | re.MULTILINE)
        if internet_from:
            headers["from"] = internet_from.group(1).strip()
            headers["date"] = internet_from.group(2).strip()
        enron_from = re.search(
            r"^\s*From:\s*(.+?/(?:ENRON|ECT)@(?:enronXgate|enronxgate|Gateway))\s+on\s+"
            r"(\d{2}/\d{2}/\d{4}\s+\d{1,2}:\d{2}(?::\d{2})?\s+[AP]M)",
            work,
            re.IGNORECASE | re.MULTILINE,
        )
        if enron_from and not headers.get("from"):
            headers["from"] = enron_from.group(1).strip()
            headers["date"] = enron_from.group(2).strip()
        lotus_inline = re.search(
            r"^\s*([A-Za-z0-9 ._'-]+@(?:ENRON|ECT))\s*\n\s*(\d{2}/\d{2}/\d{4}\s+\d{1,2}:\d{2}\s+[AP]M)",
            work,
            re.IGNORECASE | re.MULTILINE,
        )
        if lotus_inline and not headers.get("from"):
            headers["from"] = lotus_inline.group(1).strip()
            headers["date"] = lotus_inline.group(2).strip()
    sent_match = re.search(r"^\s*(?:Sent|Date):\s*(.+)$", work, re.IGNORECASE | re.MULTILINE)
    if sent_match and not headers.get("date"):
        headers["date"] = sent_match.group(1).strip()
    to_match = re.search(r"^\s*To:\s*(.+?)(?=^\s*(?:cc:|Cc:|Subject:)|\n\s*\n)", work, re.IGNORECASE | re.MULTILINE | re.DOTALL)
    if to_match:
        headers["to"] = normalize_text(to_match.group(1))
    cc_match = re.search(r"^\s*cc:[ \t]*(.*)$", work, re.IGNORECASE | re.MULTILINE)
    if cc_match:
        headers["cc"] = cc_match.group(1).strip()
    subj_match = re.search(r"^\s*Subject:\s*(.+)$", work, re.IGNORECASE | re.MULTILINE)
    if subj_match:
        headers["subject"] = subj_match.group(1).strip()
    if subj_match:
        line_end = work.find("\n", subj_match.end())
        body_start = len(work) if line_end == -1 else line_end + 1
        while body_start < len(work) and work[body_start] in "\r\n":
            body_start += 1
    else:
        body_start = find_body_start_after_headers(work)
    return headers, work[body_start:].strip() if body_start is not None else ""


def split_forward_chain(body: str, depth: int = 1, max_depth: int = 20) -> list[dict]:
    body = normalize_body_for_parsing(body)
    if depth > max_depth:
        return [{"clean_body": body.strip(), "thread_body": "", "forward_depth": depth, "parse_failure": True, "inner_headers": {}}]
    first_pos = len(body)
    for pattern in FORWARD_DELIMITERS:
        match = re.search(pattern, body, re.IGNORECASE | re.DOTALL | re.MULTILINE)
        if match and match.start() < first_pos:
            first_pos = match.start()
    if first_pos == len(body):
        return [{"clean_body": body.strip(), "thread_body": "", "forward_depth": depth, "parse_failure": False, "inner_headers": {}}]
    clean_body = body[:first_pos].strip()
    remainder = body[first_pos:].strip()
    inner_headers, inner_body = parse_inner_headers(remainder)
    inner_layers = split_forward_chain(inner_body, depth + 1, max_depth)
    return [{
        "clean_body": clean_body,
        "thread_body": remainder,
        "forward_depth": depth,
        "parse_failure": not clean_body and not inner_headers and bool(remainder),
        "inner_headers": inner_headers,
    }] + inner_layers


def _make_layer_message_id(source_message_id: str, filepath: str, depth: int, clean_body: str) -> str:
    if depth == 1 and source_message_id:
        return source_message_id
    basis = f"{source_message_id}|{filepath}|{depth}|{compute_body_hash(clean_body)}"
    return f"{source_message_id or 'synthetic'}#layer-{depth}-{hashlib.md5(basis.encode('utf-8')).hexdigest()[:12]}"


def build_record(
    msg,
    raw_bytes: bytes,
    mailbox: str,
    folder_name: str,
    canonical_folder: str,
    filepath: str,
    parser_name: str,
    parse_warnings: list[str],
) -> list[dict]:
    source_message_id = normalize_message_id(safe_get_header(msg, "Message-ID"))
    top_subject = safe_get_header(msg, "Subject")
    date_raw = safe_get_header(msg, "Date")
    top_date, bad_date = parse_date(date_raw)
    top_sender_raw = safe_get_header(msg, "From")
    top_to_raw = safe_get_header(msg, "To")
    top_cc_raw = safe_get_header(msg, "Cc") or safe_get_header(msg, "X-cc")
    top_bcc_raw = safe_get_header(msg, "Bcc") or safe_get_header(msg, "X-bcc")

    body_raw, body_warnings = extract_body(msg)
    raw_body_combined = normalize_body_for_parsing(body_raw)
    attachments = extract_attachments(msg)
    layers = split_forward_chain(raw_body_combined) if raw_body_combined else []
    if not layers:
        layers = [{"clean_body": "", "thread_body": "", "forward_depth": 1, "parse_failure": False, "inner_headers": {}}]

    combined_warnings = list(parse_warnings) + body_warnings
    if parser_name != "default":
        combined_warnings.append(f"parser:{parser_name}")
    if bad_date:
        combined_warnings.append("bad_date")

    records: list[dict] = []
    chain_thread_id = hashlib.md5((source_message_id or filepath).lower().strip().encode("utf-8")).hexdigest()
    previous_message_id = None
    multi_layer = len(layers) > 1

    for index, layer in enumerate(layers):
        depth = layer["forward_depth"]
        if depth == 1:
            sender_raw = top_sender_raw
            to_raw = top_to_raw
            cc_raw = top_cc_raw
            bcc_raw = top_bcc_raw
            subject = top_subject
            date = top_date
            layer_raw = raw_body_combined
        else:
            source_headers = layers[index - 1].get("inner_headers", {})
            sender_raw = source_headers.get("from", "")
            to_raw = source_headers.get("to", "")
            cc_raw = source_headers.get("cc", "")
            bcc_raw = ""
            subject = source_headers.get("subject") or top_subject
            date = parse_inner_date(source_headers.get("date", "")) or top_date
            layer_raw = layer.get("clean_body", "")

        clean_body = compact_clean_body(layer.get("clean_body", ""))
        thread_body = normalize_text(layer.get("thread_body", ""))
        message_id = _make_layer_message_id(source_message_id, filepath, depth, clean_body)
        from_email = normalize_email_address(sender_raw)
        to_email = normalize_address_list(to_raw)
        cc = normalize_address_list(cc_raw)
        bcc = normalize_address_list(bcc_raw)

        record = {
            "thread_id": chain_thread_id if multi_layer else None,
            "message_id": message_id,
            "parent_message_id": previous_message_id if depth > 1 else None,
            "date_utc": date,
            "from_email": from_email,
            "to_email": to_email,
            "cc": cc,
            "bcc": bcc,
            "subject": subject,
            "sender_name": extract_display_name(sender_raw),
            "receiver_names": extract_display_name(to_raw),
            "clean_body": clean_body,
            "thread_body": thread_body,
            "raw_body_combined": raw_body_combined if depth == 1 else layer_raw,
            "raw_data": raw_bytes.decode("utf-8", errors="replace"),
            "folder_path": filepath,
            "duplicate_flag": False,
            "near_duplicate_flag": False,
            "duplicate_of": None,
            "near_duplicate_of": None,
            "source_message_id": source_message_id,
            "forward_depth": depth,
            "parse_failure": bool(layer.get("parse_failure")),
            "mailbox": mailbox,
            "folder": folder_name,
            "canonical_folder": canonical_folder,
            "original_path": filepath,
            "sender": from_email,
            "to": to_email,
            "date": date,
            "thread_key": make_thread_key(subject),
            "body_clean": clean_body,
            "body_hash": compute_body_hash(clean_body),
            "attachment_count": len(attachments) if depth == 1 else 0,
            "email_type": detect_email_type(subject, raw_body_combined if depth == 1 else clean_body),
            "x_from": safe_get_header(msg, "X-From") if depth == 1 else None,
            "x_to": safe_get_header(msg, "X-To") if depth == 1 else None,
            "x_folder": safe_get_header(msg, "X-Folder") if depth == 1 else None,
            "_parent_id": previous_message_id if depth > 1 else None,
            "_parse_warnings": combined_warnings,
        }
        for key in _NULLABLE_FIELDS:
            if key in record:
                record[key] = empty_to_null(record[key])
        records.append(record)
        previous_message_id = message_id

    return records


def _build_record_legacy(
    msg,
    mailbox: str,
    folder_name: str,
    canonical_folder: str,
    filepath: str,
    parser_name: str,
    parse_warnings: list[str],
) -> dict:

    message_id     = normalize_message_id(safe_get_header(msg, "Message-ID"))
    subject        = safe_get_header(msg, "Subject")
    date_raw       = safe_get_header(msg, "Date")
    date, bad_date = parse_date(date_raw)
    sender         = normalize_email_address(safe_get_header(msg, "From"))

    body_raw, _  = extract_body(msg)
    body_clean   = normalize_text(body_raw)
    body_hash    = compute_body_hash(body_raw)

    attachments = extract_attachments(msg)

    email_type    = detect_email_type(subject, body_clean)
    forward_depth = count_forward_layers(body_clean)

    in_reply_to_raw = safe_get_header(msg, "In-Reply-To")
    references_raw  = safe_get_header(msg, "References")
    in_reply_to     = parse_references(in_reply_to_raw)
    references      = parse_references(references_raw)

    parent_id: Optional[str] = None
    if references:
        parent_id = references[-1]
    elif in_reply_to:
        parent_id = in_reply_to[0]

    combined_warnings = list(parse_warnings)
    if parser_name != "default":
        combined_warnings.append(f"parser:{parser_name}")
    if bad_date:
        combined_warnings.append("bad_date")

    record = {
        "message_id":       message_id,
        "mailbox":          mailbox,
        "folder":           folder_name,
        "canonical_folder": canonical_folder,
        "original_path":    filepath,
        "sender":           sender,
        "to":               safe_get_header(msg, "To"),
        "cc":               safe_get_header(msg, "Cc"),
        "bcc":  safe_get_header(msg, "Bcc"),
        "x_from":           safe_get_header(msg, "X-From"),
        "x_to":             safe_get_header(msg, "X-To"),
        "x_folder":         safe_get_header(msg, "X-Folder"),
        "subject":          subject,
        "date":             date,
        "thread_key":       make_thread_key(subject),
        "thread_id":        None,
        "body_clean":       body_clean,
        "body_hash":        body_hash,
        "attachment_count": len(attachments),
        "email_type":       email_type,
        "forward_depth":    forward_depth,
        "_parent_id":       parent_id,
        "_parse_warnings":  combined_warnings,
    }

    for key in _NULLABLE_FIELDS:
        if key in record:
            record[key] = empty_to_null(record[key])

    return record


def assign_thread_ids(records: list[dict]) -> list[dict]:


    id_map: dict[str, dict] = {}
    for rec in records:
        mid = rec["message_id"]
        if mid:
            id_map[mid] = rec

    children_map: dict[str, list[str]] = defaultdict(list)
    for rec in records:
        pid = rec["_parent_id"]
        mid = rec["message_id"]
        if pid and mid and pid in id_map:
            children_map[pid].append(mid)

    has_parent: set[str] = set()
    for rec in records:
        pid = rec["_parent_id"]
        mid = rec["message_id"]
        if pid and mid and pid in id_map:
            has_parent.add(mid)

    roots = [rec for rec in records if rec["message_id"] not in has_parent]

    visited: set[str] = set()
    thread_counter = 0

    def bfs_thread(root_rec: dict):
        nonlocal thread_counter
        root_mid  = root_rec["message_id"]
        thread_id = root_mid if root_mid else f"synthetic_{thread_counter}"
        thread_counter += 1

        queue = [(root_rec, 0)]

        while queue:
            rec, depth = queue.pop(0)
            mid = rec["message_id"]
            if mid in visited:
                continue
            visited.add(mid)

            rec["thread_id"] = thread_id

            for child_mid in children_map.get(mid, []):
                if child_mid not in visited and child_mid in id_map:
                    queue.append((id_map[child_mid], depth + 1))

    for root in roots:
        bfs_thread(root)

    subject_threads: dict[str, str] = {}

    for rec in records:
        mid = rec["message_id"]
        if mid and mid in visited:
            continue

        tk = rec["thread_key"]
        if tk not in subject_threads:
            thread_counter += 1
            subject_threads[tk] = f"subject_{thread_counter}_{tk[:40]}" if tk else f"orphan_{thread_counter}"

        rec["thread_id"]       = subject_threads[tk]
        rec["thread_depth"]    = 0
        rec["thread_position"] = 1

    return records


def _participant_tokens(rec: dict) -> set[str]:
    values = [rec.get("from_email") or rec.get("sender") or ""]
    for field in ("to_email", "to", "cc", "bcc"):
        value = rec.get(field)
        if isinstance(value, list):
            values.extend(value)
        elif value:
            values.append(value)
    return {normalize_email_address(str(v)) for v in values if normalize_email_address(str(v))}


def assign_thread_ids_improved(records: list[dict]) -> list[dict]:
    for rec in records:
        rec["thread_key"] = make_thread_key(rec.get("subject") or "")
        rec["parent_message_id"] = rec.get("parent_message_id") or None

    by_source: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        sid = rec.get("source_message_id")
        if sid:
            by_source[sid].append(rec)
    chain_sources = {
        sid
        for sid, group in by_source.items()
        if len(group) > 1 or any((r.get("forward_depth") or 1) > 1 for r in group)
    }
    for source_mid in chain_sources:
        full_group = by_source[source_mid]
        thread_id = hashlib.md5(source_mid.lower().strip().encode("utf-8")).hexdigest()
        previous = None
        for rec in sorted(full_group, key=lambda r: (r.get("forward_depth") or 1, r.get("date_utc") or "")):
            rec["thread_id"] = thread_id
            rec["parent_message_id"] = previous["message_id"] if previous else None
            rec["_parent_id"] = rec["parent_message_id"]
            previous = rec

    groups: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        if rec.get("source_message_id") in chain_sources:
            continue
        key = conversation_group_key(rec) or rec.get("message_id") or rec.get("folder_path") or ""
        groups[key].append(rec)

    for group_key, group in groups.items():
        stable_key = group_key.lower().strip() or "no-subject"
        thread_id = hashlib.md5(stable_key.encode("utf-8")).hexdigest()
        sorted_group = sorted(
            group,
            key=lambda r: (r.get("date_utc") or r.get("date") or "9999", r.get("message_id") or ""),
        )
        for i, rec in enumerate(sorted_group):
            rec["thread_id"] = thread_id
            parent = None
            if i > 0:
                prior = sorted_group[i - 1]
                sender = normalize_email_address(rec.get("from_email") or rec.get("sender") or "")
                prior_tokens = _participant_tokens(prior)
                if sender and (sender in prior_tokens or prior_tokens & _participant_tokens(rec)):
                    parent = prior
            rec["parent_message_id"] = parent["message_id"] if parent else None
            rec["_parent_id"] = rec["parent_message_id"]

    return records


def _record_priority(rec: dict) -> tuple:
    folder_priority = {"sent": 0, "inbox": 1, "discussion": 2}
    return (
        folder_priority.get(rec.get("canonical_folder", ""), 99),
        0 if rec.get("date_utc") or rec.get("date") else 1,
        rec.get("folder_path") or rec.get("original_path") or "",
    )


def _dedupe_receivers(rec: dict) -> tuple:
    values = []
    for key in ("to_email", "to", "cc", "bcc"):
        value = rec.get(key)
        if isinstance(value, list):
            values.extend(value)
        elif value:
            values.append(value)
    return tuple(sorted(normalize_email_address(str(v)) for v in values if v))


def detect_duplicates(records: list[dict]) -> tuple[list[dict], dict]:
    for rec in records:
        rec["duplicate_flag"] = False
        rec["near_duplicate_flag"] = False
        rec["duplicate_of"] = None
        rec["near_duplicate_of"] = None

    exact_groups: dict[tuple, list[dict]] = defaultdict(list)
    for rec in records:
        body = rec.get("clean_body") or rec.get("body_clean") or ""
        key = (
            rec.get("message_id") or "",
            rec.get("source_message_id") or "",
            rec.get("forward_depth") or 1,
            rec.get("folder_path") or rec.get("original_path") or "",
            rec.get("date_utc") or rec.get("date"),
            make_thread_key(rec.get("subject") or ""),
            normalize_email_address(rec.get("from_email") or rec.get("sender") or ""),
            _dedupe_receivers(rec),
            compute_body_hash(body),
        )
        exact_groups[key].append(rec)

    exact_duplicates = 0
    duplicate_examples = []
    unique_records = []
    dropped_ids = set()
    for group in exact_groups.values():
        keeper = sorted(group, key=_record_priority)[0]
        unique_records.append(keeper)
        for rec in group:
            if rec is keeper:
                continue
            rec["duplicate_flag"] = True
            rec["duplicate_of"] = keeper["message_id"]
            dropped_ids.add(id(rec))
            exact_duplicates += 1
            if len(duplicate_examples) < 5:
                duplicate_examples.append({
                    "kept": keeper.get("folder_path") or keeper.get("original_path"),
                    "duplicate": rec.get("folder_path") or rec.get("original_path"),
                    "subject": rec.get("subject"),
                })

    near_duplicates = 0
    near_examples = []
    candidates = [r for r in records if id(r) not in dropped_ids]
    by_sender_subject: dict[tuple, list[dict]] = defaultdict(list)
    for rec in candidates:
        key = (
            normalize_email_address(rec.get("from_email") or rec.get("sender") or ""),
            make_thread_key(rec.get("subject") or ""),
        )
        by_sender_subject[key].append(rec)

    def as_dt(value):
        if not value:
            return None
        try:
            return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except Exception:
            return None

    for group in by_sender_subject.values():
        sorted_group = sorted(group, key=lambda r: (r.get("date_utc") or r.get("date") or "", _record_priority(r)))
        for i, rec in enumerate(sorted_group):
            if rec.get("near_duplicate_flag"):
                continue
            rec_dt = as_dt(rec.get("date_utc") or rec.get("date"))
            rec_body = normalize_text(rec.get("clean_body") or rec.get("body_clean") or "")[:500]
            for candidate in sorted_group[:i]:
                cand_dt = as_dt(candidate.get("date_utc") or candidate.get("date"))
                if rec_dt and cand_dt and abs((rec_dt - cand_dt).total_seconds()) > 24 * 3600:
                    continue
                cand_body = normalize_text(candidate.get("clean_body") or candidate.get("body_clean") or "")[:500]
                if not rec_body or not cand_body:
                    continue
                similarity = SequenceMatcher(None, rec_body, cand_body).ratio()
                if similarity > 0.85:
                    keeper, duplicate = sorted([candidate, rec], key=_record_priority)
                    if duplicate.get("near_duplicate_flag"):
                        break
                    duplicate["near_duplicate_flag"] = True
                    duplicate["near_duplicate_of"] = keeper["message_id"]
                    near_duplicates += 1
                    if len(near_examples) < 5:
                        near_examples.append({
                            "kept": keeper.get("folder_path") or keeper.get("original_path"),
                            "near_duplicate": duplicate.get("folder_path") or duplicate.get("original_path"),
                            "subject": duplicate.get("subject"),
                            "similarity": round(similarity, 3),
                        })
                    break

    stats = {
        "input_count": len(records),
        "unique_count": len(unique_records),
        "duplicate_count": exact_duplicates,
        "exact_duplicate_count": exact_duplicates,
        "near_duplicate_count": near_duplicates,
        "duplicate_examples": duplicate_examples,
        "near_duplicate_examples": near_examples,
    }
    return unique_records, stats


def deduplicate_records(records: list[dict]) -> tuple[list[dict], dict]:
    return detect_duplicates(records)


def _deduplicate_records_legacy(records: list[dict]) -> tuple[list[dict], dict]:
    FOLDER_PRIORITY = {"sent": 0, "inbox": 1, "discussion": 2}

    seen_by_mid:  dict[str, dict] = {}
    seen_by_hash: dict[str, dict] = {}
    duplicates = 0

    def priority(rec: dict) -> tuple:
        folder_score = FOLDER_PRIORITY.get(rec.get("canonical_folder", ""), 99)
        has_date     = 0 if rec.get("date") else 1
        return (folder_score, has_date)

    for rec in records:
        mid  = rec["message_id"]
        bhash = rec["body_hash"]

        if mid:
            if mid in seen_by_mid:
                existing = seen_by_mid[mid]
                if priority(rec) < priority(existing):
                    existing.update(rec)
                duplicates += 1
                continue
            seen_by_mid[mid] = rec
        else:
            if bhash in seen_by_hash:
                existing = seen_by_hash[bhash]
                if priority(rec) < priority(existing):
                    existing.update(rec)
                duplicates += 1
                continue
            seen_by_hash[bhash] = rec

    unique = list(seen_by_mid.values()) + list(seen_by_hash.values())

    dedup_stats = {
        "input_count":     len(records),
        "unique_count":    len(unique),
        "duplicate_count": duplicates,
    }
    return unique, dedup_stats




def compute_thread_stats(records: list[dict]) -> dict:
 
    threads: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        tid = rec.get("thread_id") or "__no_thread__"
        threads[tid].append(rec)

    thread_sizes = [len(v) for v in threads.values()]
    if not thread_sizes:
        return {}

    participant_counts = []
    for msgs in threads.values():
        participants = set()
        for m in msgs:
            if m.get("sender"):
                participants.add(m["sender"])
        participant_counts.append(len(participants))

    return {
        "total_threads":               len(threads),
        "single_message_threads":      sum(1 for s in thread_sizes if s == 1),
        "multi_message_threads":       sum(1 for s in thread_sizes if s > 1),
        "max_thread_length":           max(thread_sizes),
        "avg_thread_length":           round(sum(thread_sizes) / len(thread_sizes), 2),
        "avg_participants_per_thread": round(
            sum(participant_counts) / len(participant_counts), 2
        ),
    }



def _detect_mode(maildir: str, allowed_top_folders: dict) -> str:
    if is_flat_numbered_mailbox(maildir):
        return "flat_numbered"
    try:
        children = [
            d.lower() for d in os.listdir(maildir)
            if os.path.isdir(os.path.join(maildir, d))
        ]
        if any(c in allowed_top_folders for c in children):
            return "mailbox"
    except Exception:
        pass
    return "maildir"


def process_maildir(
    maildir: str,
    master_jsonl: str,
    dedup_report: str,
    deduped_jsonl: Optional[str] = None,
    allowed_top_folders: Optional[dict] = None,
    target_mailboxes: Optional[list[str]] = None,
    run_dedup: bool = True,
) -> dict:

    if allowed_top_folders is None:
        allowed_top_folders = DEFAULT_ALLOWED_TOP_FOLDERS

    mode = _detect_mode(maildir, allowed_top_folders)

    if mode in ("mailbox", "flat_numbered"):
        actual_maildir       = os.path.dirname(os.path.abspath(maildir))
        mailboxes_to_process = [os.path.basename(os.path.abspath(maildir))]
        label = "flat numbered messages" if mode == "flat_numbered" else "single mailbox"
        print(f"Mode: {label} -> {os.path.basename(maildir)!r}")
    else:
        actual_maildir       = maildir
        all_mailboxes        = sorted(os.listdir(actual_maildir))
        mailboxes_to_process = all_mailboxes if target_mailboxes is None else target_mailboxes
        print(f"Mode: multi-mailbox root -> {len(mailboxes_to_process)} mailboxes")

    stats                   = defaultdict(int)
    folder_counts           = defaultdict(int)
    canonical_folder_counts = defaultdict(int)
    records: list[dict]     = []

    print(f"Maildir        : {actual_maildir}")
    print(f"Allowed folders: {', '.join(allowed_top_folders.keys())}")

    for mailbox in mailboxes_to_process:
        mailbox_root = os.path.join(actual_maildir, mailbox)
        if not os.path.isdir(mailbox_root):
            print(f"  [SKIP] {mailbox!r} — not a directory")
            continue

        processed_count = 0
        flat_numbered = mode == "flat_numbered"
        for root, dirs, files in os.walk(mailbox_root):
            if root == mailbox_root:
                if flat_numbered:
                    dirs[:] = [
                        d for d in dirs
                        if d.lower() in allowed_top_folders or _NUMBERED_MAILDIR_ENTRY.match(d)
                    ]
                else:
                    dirs[:] = [d for d in dirs if d.lower() in allowed_top_folders]

            if flat_numbered:
                canonical_folder = "inbox"
            else:
                canonical_folder = get_top_folder(root, mailbox_root, allowed_top_folders)
                if canonical_folder is None:
                    continue

            for filename in tqdm(files, desc=f"{mailbox}:{canonical_folder}", unit="file", leave=False):
                filepath = os.path.join(root, filename)
                stats["total_raw_emails"] += 1

                try:
                    msg, _raw_bytes, parser_name, parse_warnings = parse_message(filepath)
                except Exception as e:
                    stats["parse_failures"] += 1
                    continue

                folder_name = os.path.relpath(root, mailbox_root).replace("\\", "/")
                folder_counts[folder_name] += 1

                new_records = build_record(
                    msg=msg,
                    raw_bytes=_raw_bytes,
                    mailbox=mailbox,
                    folder_name=folder_name,
                    canonical_folder=canonical_folder,
                    filepath=filepath,
                    parser_name=parser_name,
                    parse_warnings=parse_warnings,
                )

                for record in new_records:
                    if not record["message_id"]:                         stats["missing_message_id"] += 1
                    if record["_parse_warnings"]:                        stats["malformed_emails"]   += 1
                    if record["attachment_count"] > 0:                   stats["emails_with_attachments"] += 1
                    if "bad_date" in record["_parse_warnings"]:          stats["bad_date_headers"]   += 1
                    stats["attachment_count"] += record["attachment_count"]

                    records.append(record)
                    canonical_folder_counts[record["canonical_folder"]] += 1
                processed_count += 1

        print(f"  {mailbox:<30} processed {processed_count} files")

    print(f"\nAssigning thread IDs to {len(records)} records …")
    records = assign_thread_ids_improved(records)

    for output_path in filter(None, [master_jsonl, dedup_report, deduped_jsonl]):
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

    INTERNAL_KEYS = {"_parent_id", "_parse_warnings"}

    with open(master_jsonl, "w", encoding="utf-8") as f:
        for record in records:
            clean = {k: v for k, v in record.items() if k not in INTERNAL_KEYS}
            f.write(json.dumps(scrub_bad_unicode(clean), ensure_ascii=False) + "\n")
    print(f"Master JSONL   -> {master_jsonl}  ({len(records)} records)")

    dedup_stats: dict = {}
    thread_stats: dict = {}
    final_records = records

    if run_dedup:
        print("Running deduplication...")
        final_records, dedup_stats = deduplicate_records(records)
        thread_stats = compute_thread_stats(final_records)
        print(
            f"Dedup          : {dedup_stats['input_count']} -> "
            f"{dedup_stats['unique_count']} unique  "
            f"({dedup_stats['duplicate_count']} duplicates removed)"
        )

        if deduped_jsonl:
            with open(deduped_jsonl, "w", encoding="utf-8") as f:
                for record in final_records:
                    clean = {k: v for k, v in record.items() if k not in INTERNAL_KEYS}
                    f.write(json.dumps(scrub_bad_unicode(clean), ensure_ascii=False) + "\n")
            print(f"Deduped JSONL  -> {deduped_jsonl}")

    stats_summary = {
        "total_raw_emails":        stats["total_raw_emails"],
        "total_extracted_emails":  len(records),
        "missing_message_id":      stats["missing_message_id"],
        "parse_failures":          stats["parse_failures"],
        "malformed_emails":        stats["malformed_emails"],
        "bad_date_headers":        stats["bad_date_headers"],
        "folder_counts":           dict(sorted(folder_counts.items())),
        "canonical_folder_counts": dict(sorted(canonical_folder_counts.items())),
        "attachment_count":        stats["attachment_count"],
        "emails_with_attachments": stats["emails_with_attachments"],
    }

    report = {
        "stats":               stats_summary,
        "dedup_stats":         dedup_stats,
        "thread_stats":        thread_stats,
        "allowed_top_folders": list(allowed_top_folders.values()),
        "generated_at":        datetime.now(timezone.utc).isoformat(),
    }

    with open(dedup_report, "w", encoding="utf-8") as f:
        json.dump(scrub_bad_unicode(report), f, indent=2, ensure_ascii=False)
    print(f"Report         -> {dedup_report}")

    return stats_summary


