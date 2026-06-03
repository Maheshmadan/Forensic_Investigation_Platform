
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import psycopg2.extras

from .pipeline_helpers import safe_str

EMAIL_IN_TEXT = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def flatten_email_field(value: Any) -> str:
    """Return first clean email from a header field (handles Python list strings)."""
    if value is None:
        return ""
    s = str(value).strip()
    if s.startswith("[") and s.endswith("]"):
        import ast

        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, list):
                for item in parsed:
                    if str(item).strip().isdigit():
                        continue
                    em = clean_email(item)
                    if em:
                        return em
        except (SyntaxError, ValueError):
            pass
    if ";" in s:
        for part in s.split(";"):
            em = clean_email(part)
            if em:
                return em
    if "," in s and "@" in s:
        for part in s.split(","):
            em = clean_email(part)
            if em:
                return em
    return clean_email(s)


def clean_email(value: Any) -> str:
    """Extract a single clean email address from messy header/participant strings."""
    s = safe_str(value).lower()
    if not s:
        return ""
    s = s.replace("'", "").replace('"', "").strip("[]")
    m = EMAIL_IN_TEXT.search(s)
    return m.group(0).lower() if m else ""


def clean_raw_value(value: Any) -> str:
    """Strip Python list brackets from raw_value (Problem 2 Bug A)."""
    if value is None:
        return ""
    s = str(value).strip()
    if not s or s.lower() in ("nan", "none"):
        return ""
    if s.startswith("[") and s.endswith("]"):
        import ast

        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, list) and parsed:
                return clean_email(parsed[0]) or str(parsed[0]).strip().strip("'\"")
            if isinstance(parsed, str):
                return clean_email(parsed) or parsed.strip()
        except (SyntaxError, ValueError):
            inner = s.strip("[]").strip()
            if inner.startswith("'") or inner.startswith('"'):
                return inner.strip("'\"")
    if (s.startswith("'") and s.endswith("'")) or (s.startswith('"') and s.endswith('"')):
        s = s[1:-1].strip()
    email = clean_email(s)
    return email if email else s


def _valid_display_name(name: str, email: str) -> str:
    """Return a human-readable display name, rejecting garbled participant values."""
    name = safe_str(name)
    if not name or name == "\x01" or len(name) < 2:
        return ""
    lower = name.lower()
    if "@" in lower or "mailto" in lower or "[notes:" in lower:
        return ""
    if email and lower == email.lower():
        return ""
    return name


def _df_from_cursor(conn, sql: str, params: tuple | None = None) -> pd.DataFrame:
    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute(sql, params)
        rows = [dict(r) for r in cur.fetchall()]
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def load_messages_from_db(conn, *, limit: Optional[int] = None) -> pd.DataFrame:
    if limit:
        return _df_from_cursor(conn, "SELECT * FROM messages ORDER BY message_id LIMIT %s", (limit,))
    return _df_from_cursor(conn, "SELECT * FROM messages ORDER BY message_id")


def load_participants_from_db(conn) -> tuple[pd.DataFrame, dict[str, dict[str, str]]]:
    df = _df_from_cursor(conn, "SELECT * FROM participants")
    return df, by_email_from_participants_df(df)


def load_message_participants_from_db(conn, message_ids: set[str]) -> pd.DataFrame:
    if not message_ids:
        return pd.DataFrame(columns=["message_id", "participant_id", "role"])
    return _df_from_cursor(
        conn,
        "SELECT message_id, participant_id, role FROM message_participants WHERE message_id = ANY(%s)",
        (list(message_ids),),
    )


def load_participants(repo_root: Path) -> tuple[pd.DataFrame, dict[str, dict[str, str]]]:
    path = repo_root / "participants.csv"
    df = pd.read_csv(path, low_memory=False)
    by_email: dict[str, dict[str, str]] = {}
    for _, row in df.iterrows():
        pid = safe_str(row.get("participant_id"))
        if not pid:
            continue
        display = _valid_display_name(safe_str(row.get("display_name")), "")
        if not display:
            display = _valid_display_name(safe_str(row.get("raw_name")), "")
        for col in ("normalized_email", "email_address"):
            email = clean_email(row.get(col))
            if not email or "@" not in email:
                continue
            canonical = display or email.split("@")[0].replace(".", " ").title()
            by_email[email] = {
                "participant_id": pid,
                "display_name": canonical,
            }
    return df, by_email


def by_email_from_participants_df(df: pd.DataFrame) -> dict[str, dict[str, str]]:
    """Build email lookup from an in-memory participants dataframe (no CSV)."""
    by_email: dict[str, dict[str, str]] = {}
    for _, row in df.iterrows():
        pid = safe_str(row.get("participant_id"))
        if not pid:
            continue
        display = _valid_display_name(safe_str(row.get("display_name")), "")
        if not display:
            display = _valid_display_name(safe_str(row.get("raw_name")), "")
        for col in ("normalized_email", "email_address"):
            email = clean_email(row.get(col))
            if not email or "@" not in email:
                continue
            canonical = display or email.split("@")[0].replace(".", " ").title()
            by_email[email] = {"participant_id": pid, "display_name": canonical}
    return by_email


def load_message_participants(
    repo_root: Path,
    message_ids: set[str] | None = None,
) -> pd.DataFrame:
    path = repo_root / "message_participants.csv"
    if message_ids is None or len(message_ids) < 50_000:
        df = pd.read_csv(path, low_memory=False)
        if message_ids:
            df = df[df["message_id"].astype(str).isin(message_ids)]
        return df
    chunks = []
    for chunk in pd.read_csv(path, chunksize=200_000, low_memory=False):
        sub = chunk[chunk["message_id"].astype(str).isin(message_ids)]
        if not sub.empty:
            chunks.append(sub)
    return pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(
        columns=["message_id", "participant_id", "role"]
    )


def best_email_for_participant(prow: pd.Series) -> str:
    """Pick the cleanest email for a participant row."""
    for col in ("normalized_email", "email_address"):
        email = clean_email(prow.get(col))
        if email:
            return email
    return ""


def _name_tokens(email: str) -> set[str]:
    """Extract meaningful name tokens from an email local part."""
    email = clean_email(email)
    if not email or "@" not in email:
        return set()
    local = email.split("@", 1)[0]
    local = re.sub(r"[/\\].*", "", local)
    parts = re.split(r"[._+\-]+", local.lower())
    return {p for p in parts if len(p) >= 4 and p.isalpha()}


def build_person_identity_index(
    by_email: dict[str, dict[str, str]],
) -> dict[str, str]:
    """
    Map each email to a canonical person key (participant_id or shared surname token).
    Collapses aliases like vince.j.kaminski@enron.com and vkaminski@aol.com.
    """
    from collections import defaultdict

    index: dict[str, str] = {}
    for email, info in by_email.items():
        index[email] = info.get("participant_id") or email

    token_groups: dict[str, set[str]] = defaultdict(set)
    for email in by_email:
        for token in _name_tokens(email):
            token_groups[token].add(email)

    for token, emails in token_groups.items():
        if len(emails) < 2:
            continue
        enron = [e for e in emails if e.endswith("@enron.com")]
        canonical_email = enron[0] if enron else sorted(emails)[0]
        key = by_email.get(canonical_email, {}).get("participant_id") or canonical_email
        for email in emails:
            index[email] = key

    return index


def same_person(
    email_a: str,
    email_b: str,
    by_email: dict[str, dict[str, str]],
    identity_index: dict[str, str] | None = None,
) -> bool:
    """True if both addresses belong to the same person (including aliases)."""
    a = clean_email(email_a)
    b = clean_email(email_b)
    if not a or not b:
        return False
    if a == b:
        return True
    if identity_index is None:
        identity_index = build_person_identity_index(by_email)
    ka = identity_index.get(a) or by_email.get(a, {}).get("participant_id", a)
    kb = identity_index.get(b) or by_email.get(b, {}).get("participant_id", b)
    if ka and kb and ka == kb:
        return True
    shared = _name_tokens(a) & _name_tokens(b)
    return bool(shared and any(len(t) >= 5 for t in shared))


def resolve_person_from_email(
    email: str,
    by_email: dict[str, dict[str, str]],
) -> tuple[str, str | None]:
    """
    Returns (normalized_value, participant_id).
    If no participant match, normalized_value = email as-is (never mangle).
    """
    email = clean_email(email)
    if not email:
        return "", None
    hit = by_email.get(email)
    if hit:
        return hit["display_name"], hit["participant_id"]
    return email, None


def header_entities_for_message(
    message_id: str,
    thread_id: str,
    msg_participants: pd.DataFrame,
    participants_df: pd.DataFrame,
    by_email: dict[str, dict[str, str]],
    id_gen,
    extracted_at: str,
) -> list[dict[str, Any]]:
    """Header-sourced Person entities via message_participants join."""
    rows: list[dict[str, Any]] = []
    sub = msg_participants[msg_participants["message_id"].astype(str) == message_id]
    seen: set[str] = set()

    for _, mp in sub.iterrows():
        pid = safe_str(mp.get("participant_id"))
        role = safe_str(mp.get("role"))
        if not pid or pid in seen:
            continue
        seen.add(pid)
        pmatch = participants_df[participants_df["participant_id"] == pid]
        if pmatch.empty:
            continue
        prow = pmatch.iloc[0]
        email = best_email_for_participant(prow)
        if not email:
            continue
        norm, resolved_pid = resolve_person_from_email(email, by_email)
        if not norm:
            norm = email
        raw = email
        is_resolved = bool(resolved_pid and norm.lower() != raw.lower())
        rows.append(
            {
                "entity_id": id_gen.next_entity(),
                "entity_type": "Person",
                "raw_value": raw,
                "normalized_value": norm,
                "source_id": message_id,
                "thread_id": thread_id,
                "confidence_score": 0.85,
                "char_start": -1,
                "char_end": -1,
                "participant_id": resolved_pid or pid,
                "is_resolved": is_resolved,
                "money_numeric": "",
                "body_used": "header",
                "extraction_note": f"Header participant ({role})",
                "extracted_at": extracted_at,
            }
        )
    return rows
