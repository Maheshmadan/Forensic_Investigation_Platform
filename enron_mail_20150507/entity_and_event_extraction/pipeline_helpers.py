"""
Small shared helpers for the unified message pipeline.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from dateutil import parser as dateutil_parser
except ImportError:
    dateutil_parser = None

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

ENTITY_CONFIDENCE_THRESHOLD = float(os.getenv("ENTITY_CONFIDENCE_THRESHOLD", "0.40"))
MESSAGE_CSV = os.getenv(
    "MESSAGE_CSV",
    r"C:\Users\Mahesh A Madan\Downloads\enron_mail_20150507\effective_body.csv",
)
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
GROQ_REQUEST_DELAY_SEC = float(os.getenv("GROQ_REQUEST_DELAY_SEC", "2.5"))
EVIDENCE_SCORE_THRESHOLD = float(os.getenv("EVIDENCE_SCORE_THRESHOLD", "0.50"))
KEY_PERSONS_INITIAL = int(os.getenv("KEY_PERSONS_PER_CASE", "6"))
KEY_PERSONS_RETRY = int(os.getenv("KEY_PERSONS_RETRY", "7"))
PERSON_SCORE_RETRY_THRESHOLD = float(os.getenv("PERSON_SCORE_RETRY_THRESHOLD", "0.80"))

# Output table column order (stable CSV headers)
ENTITY_COLUMNS = [
    "entity_id",
    "entity_type",
    "raw_value",
    "normalized_value",
    "source_id",
    "thread_id",
    "confidence_score",
    "char_start",
    "char_end",
    "participant_id",
    "is_resolved",
    "money_numeric",
    "body_used",
    "extraction_note",
    "extracted_at",
]
EVENT_COLUMNS = [
    "event_id",
    "event_type",
    "event_description",
    "event_timestamp",
    "event_timestamp_inferred",
    "confidence_score",
    "source_message_id",
    "thread_id",
    "involved_entity_ids",
    "body_used",
    "keyword_matched",
    "negation_detected",
    "event_chain_id",
    "chain_position",
    "extracted_at",
]
CASE_COLUMNS = [
    "case_id",
    "case_category",
    "case_name",
    "allegation_keywords",
    "incident_date",
    "date_range_start",
    "date_range_end",
    "case_status",
    "priority",
    "created_by",
    "created_at",
    "updated_at",
    "date_start",
    "date_end",
    "cluster_score",
    "dialogue_ratio",
    "chain_status",
    "detected_by",
    "message_count",
    "event_count",
]
EVIDENCE_COLUMNS = [
    "evidence_id",
    "case_id",
    "message_id",
    "thread_id",
    "attachment_id",
    "event_id",
    "entity_id",
    "relevance_reason",
    "added_by",
    "added_at",
]
TRIAGE_COLUMNS = [
    "triage_id",
    "message_id",
    "case_id",
    "triage_label",
    "triage_score",
    "keyword_score",
    "person_score",
    "time_score",
    "priority_rank",
    "cluster_id",
    "is_representative",
    "processed_at",
]
NOTE_COLUMNS = [
    "note_id",
    "case_id",
    "event_id",
    "entity_id",
    "note_text",
    "note_type",
    "created_by",
    "created_at",
    "is_privileged",
    "groq_model_used",
]
# Explicit case -> ordered events mapping (Module 5.3 output, consumed by 5.5).
CASE_EVENTS_COLUMNS = [
    "case_id",
    "event_id",
    "sequence_position",
    "event_timestamp",
    "source_message_id",
    "added_at",
]
# Explicit message-to-message chain links (Module 5.4 output, consumed by 5.5).
EVIDENCE_CHAIN_COLUMNS = [
    "chain_id",
    "case_id",
    "source_message_id",
    "target_message_id",
    "relationship_type",
    "link_reason",
    "confidence_score",
]

TINY_REPLY_RE = re.compile(
    r"^(ok|okay|agreed|sounds good|thanks|thank you|thank u|yes|no|yep|sure|got it|"
    r"will do|noted|received|perfect|great|done|confirmed)\s*[.!]?$",
    re.IGNORECASE,
)

EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")

NEGATION_RE = re.compile(
    r"\b(not|never|no|n't|cannot|can't|won't|don't|didn't|hasn't|haven't|"
    r"without|denied|reject(?:ed|ion)?)\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Readable ID generators (spec Part 8)
# ---------------------------------------------------------------------------

@dataclass
class IdGenerator:
    entity: int = 0
    event: int = 0
    evidence: int = 0
    note: int = 0
    case: int = 0
    triage: int = 0

    def next_entity(self) -> str:
        self.entity += 1
        return f"ENT{self.entity:05d}"

    def next_event(self) -> str:
        self.event += 1
        return f"EVENT{self.event:04d}"

    def next_evidence(self) -> str:
        self.evidence += 1
        return f"EVLINK{self.evidence:04d}"

    def next_note(self) -> str:
        self.note += 1
        return f"NOTE{self.note:04d}"

    def next_case(self) -> str:
        self.case += 1
        return f"CASE{self.case:03d}"

    def next_triage(self) -> str:
        self.triage += 1
        return f"TRQ{self.triage:05d}"


# ---------------------------------------------------------------------------
# String / body helpers
# ---------------------------------------------------------------------------

def safe_str(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    s = str(value).strip()
    return "" if s.lower() in ("nan", "none", "") else s


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_date(value: str) -> datetime | None:
    if not value or not dateutil_parser:
        return None
    try:
        dt = dateutil_parser.parse(str(value), fuzzy=True)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return None


def check_effective_body_prerequisite(message_df: pd.DataFrame) -> None:
    """Module 00 gate - stop if any row lacks effective_body."""
    if "effective_body" not in message_df.columns:
        raise SystemExit("STOP. effective_body column missing from message CSV.")
    bad = message_df[
        message_df["effective_body"].isna()
        | (message_df["effective_body"].astype(str).str.strip() == "")
    ]
    count = len(bad)
    print(f"Prerequisite check: {count} rows with missing effective_body")
    if count > 0:
        raise SystemExit("STOP. Module 00 is incomplete - effective_body missing on some rows.")


def is_tiny_reply(text: str) -> bool:
    t = text.strip()
    if not t:
        return False
    return bool(TINY_REPLY_RE.match(t))


def choose_body(row: pd.Series) -> tuple[str | None, str | None, str | None]:
    """
    Pick extraction text for one message.

    Returns:
        (input_text, body_used, extraction_note)
        All None means skip extraction (tiny reply rule).
    """
    clean = safe_str(row.get("clean_body"))
    effective = safe_str(row.get("effective_body"))

    if clean and len(clean) > 30:
        return clean, "clean_body", None

    if clean and is_tiny_reply(clean):
        return None, None, None

    if not clean or len(clean) <= 30:
        if effective:
            note = (
                "Extracted from forward-resolved body. Original content attributed "
                "to forwarded_author field."
            )
            return effective, "effective_body", note
        return None, None, None

    return None, None, None


def find_span(text: str, raw_value: str, start_hint: int | None = None) -> tuple[int, int]:
    """Return char_start, char_end inside text."""
    if not raw_value or not text:
        return 0, 0
    pos = text.find(raw_value, start_hint or 0)
    if pos < 0:
        pos = text.lower().find(raw_value.lower())
    if pos < 0:
        return 0, max(len(raw_value), 0)
    return pos, pos + len(raw_value)


def has_negation_near(text: str, start: int, end: int, window: int = 80) -> bool:
    """True if negation appears within `window` chars of the match span."""
    lo = max(0, start - window)
    hi = min(len(text), end + window)
    return bool(NEGATION_RE.search(text[lo:hi]))


def build_participants_table(message_df: pd.DataFrame) -> pd.DataFrame:
    """Build a simple participants lookup from message headers."""
    rows: list[dict] = []
    seen_emails: set[str] = set()

    def add_person(email: str, display_name: str) -> None:
        email = email.strip().lower()
        if not email or email in seen_emails:
            return
        seen_emails.add(email)
        name = display_name.strip() or email.split("@")[0].replace(".", " ").title()
        rows.append(
            {
                "participant_id": f"P{len(rows) + 1:04d}",
                "email": email,
                "display_name": name,
            }
        )

    for _, row in message_df.iterrows():
        add_person(safe_str(row.get("from_email")), safe_str(row.get("sender_name")))
        for part in re.split(r"[;,]", safe_str(row.get("to_email"))):
            part = part.strip()
            if EMAIL_RE.match(part):
                add_person(part, "")

    print(f"Built participants table: {len(rows)} people")
    return pd.DataFrame(rows)


def pick_key_person_ids(
    participants_df: pd.DataFrame,
    message_df: pd.DataFrame,
    keywords: list[str],
    limit: int | None = None,
) -> list[str]:
    """
    Pick participant_ids for people active in keyword-related messages.
    Includes senders, To, and Cc (not only From) to widen person_score coverage.
    """
    if participants_df.empty:
        return []
    limit = limit if limit is not None else KEY_PERSONS_INITIAL
    limit = max(5, min(limit, 10))

    kw_lower = [k.lower() for k in keywords]
    email_counts: dict[str, int] = {}
    text_col = "effective_body" if "effective_body" in message_df.columns else "clean_body"

    def bump(email: str, weight: int = 1) -> None:
        email = email.strip().lower()
        if email and "@" in email:
            email_counts[email] = email_counts.get(email, 0) + weight

    for _, row in message_df.iterrows():
        body = safe_str(row.get(text_col)).lower()
        if not body or not any(k in body for k in kw_lower):
            continue
        bump(safe_str(row.get("from_email")), weight=2)
        for part in re.split(r"[;,]", safe_str(row.get("to_email"))):
            bump(part, weight=1)
        for part in re.split(r"[;,]", safe_str(row.get("cc"))):
            bump(part, weight=1)

    top_emails = sorted(email_counts, key=email_counts.get, reverse=True)[:limit]
    ids: list[str] = []
    seen: set[str] = set()
    for email in top_emails:
        match = participants_df[participants_df["email"].str.lower() == email]
        if not match.empty:
            pid = str(match.iloc[0]["participant_id"])
            if pid not in seen:
                seen.add(pid)
                ids.append(pid)
    return ids


def key_person_display_names(
    key_person_ids: list[str],
    participants_df: pd.DataFrame,
) -> set[str]:
    """Lowercased display names and emails for key persons (entity name matching)."""
    names: set[str] = set()
    if participants_df.empty:
        return names
    for pid in key_person_ids:
        match = participants_df[participants_df["participant_id"] == pid]
        if match.empty:
            continue
        row = match.iloc[0]
        for val in (row.get("display_name"), row.get("email")):
            s = safe_str(val).lower()
            if s:
                names.add(s)
                for token in s.replace("@", " ").replace(".", " ").split():
                    if len(token) > 2:
                        names.add(token)
    return names


def build_alias_map(participants_df: pd.DataFrame) -> dict[str, str]:
    """Map name variants to canonical display_name."""
    alias: dict[str, str] = {}
    nicknames = {
        "bob": "robert",
        "rob": "robert",
        "bill": "william",
        "jim": "james",
        "mike": "michael",
        "dave": "david",
        "tom": "thomas",
        "steve": "steven",
        "liz": "elizabeth",
        "chris": "christopher",
    }

    for _, p in participants_df.iterrows():
        canonical = safe_str(p.get("display_name"))
        if not canonical:
            continue
        alias[canonical.lower()] = canonical
        for token in canonical.lower().split():
            alias[token] = canonical
            if token in nicknames:
                alias[nicknames[token]] = canonical
        email = safe_str(p.get("email"))
        if email:
            alias[email.lower()] = canonical
            local = email.split("@")[0]
            alias[local.replace(".", " ")] = canonical
            alias[local] = canonical

    return alias


def triage_label_from_score(score: float) -> str:
    if score >= 0.6:
        return "Relevant"
    if score >= EVIDENCE_SCORE_THRESHOLD:
        return "Needs Review"
    return "Irrelevant"


def compute_time_proximity_score(msg_date: datetime | None, incident_date: datetime | None) -> float:
    if not msg_date or not incident_date:
        return 0.1
    days = abs((msg_date - incident_date).days)
    if days <= 7:
        return 1.0
    if days <= 30:
        return 0.7
    if days <= 90:
        return 0.4
    return 0.1


def compute_keyword_score(body_lower: str, keywords: list[str]) -> float:
    if not keywords:
        return 0.0
    hits = sum(1 for k in keywords if k.lower() in body_lower)
    return hits / len(keywords)


def compute_person_score(
    row: pd.Series,
    key_person_ids: list[str],
    participants_df: pd.DataFrame,
    entity_rows: list[dict],
) -> float:
    if not key_person_ids or participants_df.empty:
        return 0.0
    key_set = set(key_person_ids)
    from_email = safe_str(row.get("from_email")).lower()
    to_email = safe_str(row.get("to_email")).lower()

    def email_to_pid(email: str) -> str | None:
        if not email:
            return None
        match = participants_df[participants_df["email"].str.lower() == email.lower()]
        if match.empty:
            return None
        return str(match.iloc[0]["participant_id"])

    for email in [from_email] + re.split(r"[;,]", to_email):
        email = email.strip().lower()
        pid = email_to_pid(email)
        if pid and pid in key_set:
            return 1.0

    for ent in entity_rows:
        pid = ent.get("participant_id")
        if pid and str(pid) in key_set:
            return 1.0
        if ent.get("entity_type") == "Person":
            norm = safe_str(ent.get("normalized_value")).lower()
            raw = safe_str(ent.get("raw_value")).lower()
            key_names = key_person_display_names(list(key_set), participants_df)
            if norm in key_names or raw in key_names:
                return 1.0
            for name in key_names:
                if name and (name in norm or name in raw):
                    return 1.0
    return 0.0


def compute_person_score_message_participants(
    message_id: str,
    msg_participants: pd.DataFrame,
    participants_df: pd.DataFrame,
) -> float:
    sub = msg_participants[msg_participants["message_id"].astype(str) == message_id]
    if sub.empty:
        return 0.0
    pids = set(sub["participant_id"].astype(str))
    known = set(participants_df["participant_id"].astype(str))
    return 1.0 if pids.intersection(known) else 0.0


def audit_evidence_person_scores(
    evidence_links: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    After evidence_links are built: per-case person_score=0 rate.
    needs_retry is True if any case has >80% links with person_score=0.
    """
    if not evidence_links:
        return {"needs_retry": False, "per_case": {}, "overall_zero_pct": 0.0}

    per_case: dict[str, dict[str, Any]] = {}
    needs_retry = False
    total = len(evidence_links)
    total_zero = sum(1 for el in evidence_links if float(el.get("person_score", 0)) < 1.0)

    by_case: dict[str, list[dict]] = {}
    for el in evidence_links:
        by_case.setdefault(el.get("case_id", ""), []).append(el)

    for case_id, rows in by_case.items():
        n = len(rows)
        zero = sum(1 for r in rows if float(r.get("person_score", 0)) < 1.0)
        one = n - zero
        zero_pct = zero / n if n else 0.0
        per_case[case_id] = {
            "links": n,
            "person_score_1": one,
            "person_score_0": zero,
            "zero_pct": round(zero_pct, 3),
        }
        if n >= 5 and zero_pct > PERSON_SCORE_RETRY_THRESHOLD:
            needs_retry = True

    overall_zero_pct = total_zero / total if total else 0.0
    if total >= 10 and overall_zero_pct > PERSON_SCORE_RETRY_THRESHOLD:
        needs_retry = True

    return {
        "needs_retry": needs_retry,
        "per_case": per_case,
        "overall_zero_pct": round(overall_zero_pct, 3),
        "total_links": total,
    }


def print_person_score_audit(audit: dict[str, Any]) -> None:
    print("\n--- Person score audit (evidence_links) ---")
    print(f"  Total evidence links: {audit.get('total_links', 0)}")
    print(f"  Overall person_score=0: {audit.get('overall_zero_pct', 0):.1%}")
    for case_id, info in audit.get("per_case", {}).items():
        print(
            f"  {case_id}: links={info['links']} | "
            f"person_score=1: {info['person_score_1']} | "
            f"person_score=0: {info['person_score_0']} "
            f"({info['zero_pct']:.1%} zero)"
        )
    if audit.get("needs_retry"):
        print(
            f"  ACTION: >{PERSON_SCORE_RETRY_THRESHOLD:.0%} person_score=0 — "
            f"expanding key persons to {KEY_PERSONS_RETRY} and re-running triage."
        )
    else:
        print("  Person score coverage OK (no triage retry needed).")


def audit_analyst_notes(notes: list[dict[str, Any]]) -> dict[str, Any]:
    """Flag template/fallback notes vs real Groq prose."""
    if not notes:
        return {
            "ok": False,
            "count": 0,
            "message": "No analyst notes generated.",
            "fallback_count": 0,
            "samples": [],
        }
    fallback_phrases = (
        "automated extraction found",
        "manual review recommended",
        "events recorded:",
    )
    fallback = []
    good = []
    for n in notes:
        text = safe_str(n.get("note_text")).lower()
        if any(p in text for p in fallback_phrases):
            fallback.append(n)
        else:
            good.append(n)

    samples = [safe_str(n.get("note_text"))[:280] for n in good[:5]]
    ok = len(good) >= max(1, len(notes) // 2)

    return {
        "ok": ok,
        "count": len(notes),
        "fallback_count": len(fallback),
        "good_count": len(good),
        "samples": samples,
        "message": "OK" if ok else "Most notes look like fallbacks — check GROQ_API_KEY.",
    }


def print_analyst_notes_audit(audit: dict[str, Any]) -> None:
    print("\n--- Analyst notes audit ---")
    print(f"  {audit.get('message')}")
    print(f"  Total notes: {audit.get('count')} | Groq-quality: {audit.get('good_count')} | Fallback: {audit.get('fallback_count')}")
    for i, sample in enumerate(audit.get("samples", []), 1):
        print(f"  Sample {i}: {sample[:200]}...")


class IncrementalCsvSaver:
    """Append rows to a CSV immediately so partial pipeline runs keep results."""

    def __init__(self, path: Path, columns: list[str]):
        self.path = Path(path)
        self.columns = columns
        self.row_count = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(columns=columns).to_csv(self.path, index=False)
        print(f"  Incremental output: {self.path.name} (fresh file)")

    def append(self, rows: list[dict]) -> None:
        if not rows:
            return
        df = pd.DataFrame(rows)
        for col in self.columns:
            if col not in df.columns:
                df[col] = ""
        df = df[self.columns]
        df.to_csv(self.path, mode="a", header=False, index=False)
        self.row_count += len(df)


def detect_compute_device() -> str:
    """
    Pick best device for GLiNER: cuda > mps > cpu.
    Override with env GLINER_DEVICE=auto|cuda|mps|cpu
    """
    forced = os.getenv("GLINER_DEVICE", "auto").strip().lower()

    try:
        import torch
    except ImportError:
        print("PyTorch not installed - entity model will use CPU / regex only")
        return "cpu"

    if forced == "cpu":
        print("GLiNER device: CPU (forced)")
        return "cpu"

    if forced == "cuda":
        if torch.cuda.is_available():
            print(f"GLiNER device: CUDA ({torch.cuda.get_device_name(0)})")
            return "cuda"
        print("GLINER_DEVICE=cuda but no GPU found - using CPU")
        return "cpu"

    if forced == "mps":
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            print("GLiNER device: Apple MPS")
            return "mps"
        print("GLINER_DEVICE=mps but MPS not available - using CPU")
        return "cpu"

    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"GLiNER device: CUDA ({name}, {vram:.1f} GB)")
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        print("GLiNER device: Apple MPS")
        return "mps"

    print("GLiNER device: CPU (no GPU detected)")
    return "cpu"


# ---------------------------------------------------------------------------
# Explicit mapping tables: case_events + evidence_chain (Modules 5.3/5.4 -> 5.5)
# ---------------------------------------------------------------------------

def _safe_position(value: Any) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def build_case_events(events: list[dict], created_at: str | None = None) -> list[dict]:
    """One row per (case, event) for chained events, ordered by chain_position.

    Makes the case -> ordered events relationship explicit so Module 5.5 does not
    have to re-derive it from events.event_chain_id.
    """
    created_at = created_at or now_utc()
    rows: list[dict] = []
    for ev in events:
        cid = safe_str(ev.get("event_chain_id"))
        if not cid:
            continue
        rows.append(
            {
                "case_id": cid,
                "event_id": safe_str(ev.get("event_id")),
                "sequence_position": _safe_position(ev.get("chain_position")),
                "event_timestamp": safe_str(ev.get("event_timestamp")),
                "source_message_id": safe_str(ev.get("source_message_id")),
                "added_at": created_at,
            }
        )
    rows.sort(key=lambda r: (r["case_id"], r["sequence_position"]))
    return rows


def build_evidence_chain(
    cases: list[dict],
    events: list[dict],
    message_df: pd.DataFrame,
) -> list[dict]:
    """Message-to-message links along each case chain (consecutive in time).

    relationship_type:
      - "reply"       when parent_message_id connects the two messages
      - "same_thread" when both are in the same thread
      - "sequential"  otherwise (next message in the chronological chain)
    """
    parent_by_msg: dict[str, str] = {}
    thread_by_msg: dict[str, str] = {}
    date_by_msg: dict[str, Any] = {}
    if not message_df.empty:
        for _, m in message_df.iterrows():
            mid = safe_str(m.get("message_id"))
            if not mid:
                continue
            parent_by_msg[mid] = safe_str(m.get("parent_message_id"))
            thread_by_msg[mid] = safe_str(m.get("thread_id"))
            date_by_msg[mid] = parse_date(safe_str(m.get("date_utc")))

    events_by_chain: dict[str, list[dict]] = {}
    for ev in events:
        cid = safe_str(ev.get("event_chain_id"))
        if cid:
            events_by_chain.setdefault(cid, []).append(ev)

    epoch = datetime.min.replace(tzinfo=timezone.utc)
    rows: list[dict] = []
    for case in cases:
        cid = safe_str(case.get("case_id"))
        chain_events = events_by_chain.get(cid, [])
        if not chain_events:
            continue

        def _key(e: dict) -> tuple:
            d = date_by_msg.get(safe_str(e.get("source_message_id")))
            return (d or epoch, _safe_position(e.get("chain_position")))

        ordered: list[str] = []
        seen: set[str] = set()
        for ev in sorted(chain_events, key=_key):
            mid = safe_str(ev.get("source_message_id"))
            if mid and mid not in seen:
                seen.add(mid)
                ordered.append(mid)

        for i in range(1, len(ordered)):
            src, tgt = ordered[i - 1], ordered[i]
            if parent_by_msg.get(tgt) == src or parent_by_msg.get(src) == tgt:
                rel = "reply"
            elif thread_by_msg.get(src) and thread_by_msg.get(src) == thread_by_msg.get(tgt):
                rel = "same_thread"
            else:
                rel = "sequential"
            rows.append(
                {
                    "chain_id": cid,
                    "case_id": cid,
                    "source_message_id": src,
                    "target_message_id": tgt,
                    "relationship_type": rel,
                    "link_reason": f"{rel} link between {src} and {tgt} in chain {cid}",
                    "confidence_score": 0.7,
                }
            )
    return rows


# ---------------------------------------------------------------------------
# Pipeline validation (spec Part 6 — lightweight checks)
# ---------------------------------------------------------------------------

def _entity_ids_from_event(ev: dict) -> list[str]:
    raw = ev.get("involved_entity_ids") or "[]"
    if isinstance(raw, list):
        return [str(x) for x in raw if x]
    try:
        p = json.loads(raw) if isinstance(raw, str) else []
        return [str(x) for x in p] if isinstance(p, list) else []
    except json.JSONDecodeError:
        return []


def _raw_value_has_list_brackets(value: Any) -> bool:
    s = str(value)
    return s.startswith("[") and ("'" in s or '"' in s)


def run_flow_validation(
    cases: list[dict],
    evidence_links: list[dict],
    events: list[dict],
    entities: list[dict],
    notes: list[dict],
    message_df: pd.DataFrame,
    msg_participants: pd.DataFrame,
    participants_df: pd.DataFrame,
    output_path: Path | None = None,
    max_cases: int = 4,
) -> dict[str, Any]:
    """Section 7 flow validation for top case chains."""
    entities_by_id = {e["entity_id"]: e for e in entities}
    events_by_id = {e["event_id"]: e for e in events}
    msg_ids = set(message_df["message_id"].astype(str))
    forbidden = {
        "triage_label",
        "triage_score",
        "keyword_score",
        "person_score",
        "time_score",
        "is_chain_anchor",
        "chain_position",
    }

    ranked = sorted(
        cases,
        key=lambda c: float(c.get("cluster_score") or 0),
        reverse=True,
    )[:max_cases]
    if not ranked and cases:
        ranked = cases[:max_cases]

    results: list[dict[str, Any]] = []
    print("\nFLOW CHECK SUMMARY")
    print("=" * 50)

    for case in ranked:
        cid = case["case_id"]
        el = [x for x in evidence_links if x.get("case_id") == cid]
        ev_ids = {safe_str(x.get("event_id")) for x in el if safe_str(x.get("event_id"))}
        evs = [events_by_id[eid] for eid in ev_ids if eid in events_by_id]
        ent_ids: set[str] = set()
        for ev in evs:
            ent_ids.update(_entity_ids_from_event(ev))
        ents = [entities_by_id[eid] for eid in ent_ids if eid in entities_by_id]

        failures: list[str] = []
        if not safe_str(case.get("case_category")):
            failures.append("missing case_category")
        if case.get("cluster_score") in (None, ""):
            failures.append("missing cluster_score")
        if len(el) < 3:
            failures.append("evidence_count < 3")
        if len(evs) < 1:
            failures.append("event_count < 1")
        if len(ents) < 3:
            failures.append("entity_count < 3")
        case_notes = [n for n in notes if n.get("case_id") == cid]
        if not case_notes:
            failures.append("analyst note missing")
        elif not any("[MSG" in safe_str(n.get("note_text")) for n in case_notes):
            failures.append("note missing [MSG] citation")
        if forbidden.intersection(el[0].keys() if el else set()):
            failures.append("triage columns in evidence_links")
        for ent in ents:
            if _raw_value_has_list_brackets(ent.get("raw_value")):
                failures.append("list brackets in entity.raw_value")
                break
            if ent.get("body_used") == "header" and int(ent.get("char_start", 0)) != -1:
                failures.append("header entity char_start != -1")
                break
            norm = safe_str(ent.get("normalized_value"))
            raw = safe_str(ent.get("raw_value"))
            if "@" in raw and norm.replace(".", "").replace("@", "").isalnum() and " " not in norm:
                if norm.lower().replace(".", "") == raw.lower().replace("@", "").replace(".", ""):
                    failures.append("mangled normalized_value for email")
                    break
        for ev in evs:
            if safe_str(ev.get("event_chain_id")) != cid:
                failures.append("event_chain_id mismatch")
                break
        for link in el:
            if safe_str(link.get("message_id")) not in msg_ids:
                failures.append("invalid evidence message_id")
                break

        passed = len(failures) == 0
        line = (
            f"Case {cid} {case.get('case_name', '')[:30]:30} : "
            f"evidence={len(el)} events={len(evs)} entities={len(ents)} "
            f"notes={len(case_notes)} {'PASS' if passed else 'FAIL -> ' + ', '.join(failures)}"
        )
        print(line)
        results.append(
            {
                "case_id": cid,
                "case_name": case.get("case_name"),
                "checks": {
                    "evidence_count": len(el),
                    "event_count": len(evs),
                    "entity_count": len(ents),
                    "analyst_note_exists": bool(case_notes),
                    "PASS": passed,
                    "failures": failures,
                },
            }
        )

    payload = {"flow_validation": results, "generated_at": now_utc()}
    out = output_path or Path(__file__).resolve().parent / "test_flow_output.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)
    print(f"Flow validation written to {out}")
    return payload


def validate_pipeline_outputs(
    message_df: pd.DataFrame,
    entities: list[dict],
    events: list[dict],
    cases: list[dict],
    evidence_links: list[dict],
    notes: list[dict],
    message_text_lookup: dict[str, str],
) -> bool:
    ok = True
    msg_ids = set(message_df["message_id"].astype(str))

    print("\n--- Validation ---")

    if not cases:
        print("WARN cases: no chains created (clustering may need more events)")
    else:
        cats = {c.get("case_category") for c in cases}
        print(f"OK cases: {len(cases)} chains across {len(cats)} categories")

    bad_src = [e for e in entities if e.get("source_id") not in msg_ids]
    if bad_src:
        print(f"FAIL entities: {len(bad_src)} rows with invalid source_id")
        ok = False
    else:
        print(f"OK entities: {len(entities)} rows, all source_id valid")

    span_ok = 0
    for ent in entities[: min(20, len(entities))]:
        if int(ent.get("char_start", 0)) < 0:
            continue
        mid = ent.get("source_id", "")
        body = message_text_lookup.get(mid, "")
        raw = ent.get("raw_value", "")
        cs, ce = int(ent.get("char_start", 0)), int(ent.get("char_end", 0))
        if body and raw and 0 <= cs < ce <= len(body) and body[cs:ce] == raw:
            span_ok += 1
    if entities and span_ok < min(10, len(entities) // 2):
        print(f"WARN entities: only {span_ok}/20 spot checks passed char span test")
    else:
        print(f"OK entities: char span spot-check {span_ok}/20")

    empty_involved = sum(
        1 for ev in events if not json.loads(ev.get("involved_entity_ids") or "[]")
    )
    if events and empty_involved / len(events) > 0.5:
        print(
            f"WARN events: {empty_involved}/{len(events)} have empty involved_entity_ids"
        )
    else:
        print(f"OK events: {len(events)} rows")

    bad_desc = [
        ev
        for ev in events
        if "Keyword match" in str(ev.get("event_description", ""))
        or "[" not in str(ev.get("event_description", ""))
    ]
    if bad_desc:
        print(f"WARN events: {len(bad_desc)} descriptions look low quality")
    else:
        print("OK events: descriptions include citations")

    bad_ev = [el for el in evidence_links if el.get("message_id") not in msg_ids]
    if bad_ev:
        print(f"FAIL evidence_links: {len(bad_ev)} invalid message_id")
        ok = False
    else:
        print(f"OK evidence_links: {len(evidence_links)} rows")

    generic_reason = [
        el
        for el in evidence_links
        if not el.get("relevance_reason")
        or len(str(el.get("relevance_reason", ""))) < 40
    ]
    if generic_reason and evidence_links:
        print(f"WARN evidence: {len(generic_reason)} rows with short/generic relevance_reason")
    else:
        print("OK evidence: relevance_reason populated")

    if notes:
        first_person = sum(
            1 for n in notes if str(n.get("note_text", "")).strip().lower().startswith("i ")
        )
        if first_person:
            print(f"WARN notes: {first_person} use first person")
        print(f"OK analyst_notes: {len(notes)} rows")
    else:
        print("WARN analyst_notes: no rows generated")

    return ok
