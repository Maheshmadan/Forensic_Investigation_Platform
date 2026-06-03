"""
Message scoring: triage_queue (all scores) + evidence_links (score >= 0.50 only).
Three-level evidence linking (Section 2).
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from .config import EVIDENCE_MIN_SCORE, KEYWORD_TOPIC_FLOOR
from .data_loaders import clean_email, flatten_email_field, resolve_person_from_email
from .pipeline_helpers import (
    IdGenerator,
    compute_keyword_score,
    compute_person_score_message_participants,
    compute_time_proximity_score,
    now_utc,
    parse_date,
    safe_str,
    triage_label_from_score,
)


def score_messages(
    message_df: pd.DataFrame,
    cases: list[dict[str, Any]],
    events_by_message: dict[str, list[dict]],
    entities_by_message: dict[str, list[dict]],
    msg_participants: pd.DataFrame,
    participants_df: pd.DataFrame,
    message_text_lookup: dict[str, str],
    id_gen: IdGenerator,
    event_assignments: dict[str, dict[str, Any]] | None = None,
    by_email: dict[str, dict[str, str]] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Returns (evidence_links, triage_queue_rows)."""
    evidence: list[dict] = []
    triage: list[dict] = []
    added_at = now_utc()
    rank_by_case: dict[str, int] = {}
    event_assignments = event_assignments or {}
    by_email = by_email or {}

    entities_by_id: dict[str, dict] = {}
    for rows in entities_by_message.values():
        for ent in rows:
            entities_by_id[ent["entity_id"]] = ent

    chain_messages_by_case: dict[str, set[str]] = {}
    for case in cases:
        cid = case["case_id"]
        mids: set[str] = set()
        for mid, evts in events_by_message.items():
            for ev in evts:
                eid = safe_str(ev.get("event_id"))
                assigned = event_assignments.get(eid, {})
                chain_id = safe_str(assigned.get("event_chain_id")) or safe_str(
                    ev.get("event_chain_id")
                )
                if chain_id == cid:
                    mids.add(str(mid))
        chain_messages_by_case[cid] = mids

    mp_by_message: dict[str, set[str]] = {}
    if not msg_participants.empty:
        for mid_val, pid_val in zip(
            msg_participants["message_id"].astype(str),
            msg_participants["participant_id"].astype(str),
        ):
            mp_by_message.setdefault(mid_val, set()).add(pid_val)

    chain_participants_by_case: dict[str, set[str]] = {}
    for cid, mids in chain_messages_by_case.items():
        pids: set[str] = set()
        for mid in mids:
            pids |= mp_by_message.get(str(mid), set())
        chain_participants_by_case[cid] = pids

    for _, row in message_df.iterrows():
        message_id = safe_str(row.get("message_id"))
        if not message_id:
            continue
        thread_id = safe_str(row.get("thread_id"))
        body_lower = message_text_lookup.get(message_id, "").lower()
        subject_lower = safe_str(row.get("subject")).lower()
        combined_text = f"{body_lower} {subject_lower}"
        msg_dt = parse_date(safe_str(row.get("date_utc")))
        msg_events = events_by_message.get(message_id, [])

        for case in cases:
            cid = case["case_id"]
            kws = json.loads(case.get("allegation_keywords", "[]"))
            start = parse_date(case.get("date_range_start", ""))
            end = parse_date(case.get("date_range_end", ""))

            if start and msg_dt and msg_dt < start:
                continue
            if end and msg_dt and msg_dt > end:
                continue

            keyword_score = compute_keyword_score(combined_text, kws)
            person_score = compute_person_score_message_participants(
                message_id, msg_participants, participants_df
            )
            incident = parse_date(case.get("incident_date", ""))
            time_score = compute_time_proximity_score(msg_dt, incident)

            triage_score = 0.40 * keyword_score + 0.35 * person_score + 0.25 * time_score
            in_chain = message_id in chain_messages_by_case.get(cid, set())
            if in_chain:
                triage_score = max(triage_score, EVIDENCE_MIN_SCORE + 0.05)
            label = triage_label_from_score(triage_score)

            rank_by_case[cid] = rank_by_case.get(cid, 0) + 1
            triage.append(
                {
                    "triage_id": id_gen.next_triage(),
                    "message_id": message_id,
                    "case_id": cid,
                    "triage_label": label,
                    "triage_score": round(triage_score, 3),
                    "keyword_score": round(keyword_score, 3),
                    "person_score": person_score,
                    "time_score": round(time_score, 3),
                    "priority_rank": rank_by_case[cid],
                    "cluster_id": "",
                    "is_representative": False,
                    "processed_at": added_at,
                }
            )

            if triage_score < EVIDENCE_MIN_SCORE:
                continue
            if not in_chain:
                if keyword_score < KEYWORD_TOPIC_FLOOR:
                    continue
                msg_pids = mp_by_message.get(message_id, set())
                if not (msg_pids & chain_participants_by_case.get(cid, set())):
                    continue

            _append_message_evidence(
                evidence,
                id_gen,
                case,
                row,
                message_id,
                thread_id,
                kws,
                combined_text,
                keyword_score,
                msg_events,
                entities_by_id,
                entities_by_message.get(message_id, []),
                by_email,
                added_at,
            )

    print(
        f"Scoring: {len(triage)} triage_queue rows, {len(evidence)} evidence_links "
        f"(threshold {EVIDENCE_MIN_SCORE}, topic floor {KEYWORD_TOPIC_FLOOR}, "
        f"chain-participant overlap required)"
    )
    return evidence, triage


def _append_message_evidence(
    evidence: list[dict],
    id_gen: IdGenerator,
    case: dict,
    row: pd.Series,
    message_id: str,
    thread_id: str,
    kws: list[str],
    combined_text: str,
    keyword_score: float,
    msg_events: list[dict],
    entities_by_id: dict[str, dict],
    ent_rows: list[dict],
    by_email: dict[str, dict[str, str]],
    added_at: str,
) -> None:
    """Row 1 message-level; Row 2/3 only when events exist on this message."""
    reason = _relevance_reason(row, case, kws, combined_text, keyword_score, by_email)

    evidence.append(
        _evidence_row(id_gen, case["case_id"], message_id, thread_id, None, None, reason, added_at)
    )

    if not msg_events:
        return

    for evt in msg_events:
        eid = safe_str(evt.get("event_id"))
        if not eid:
            continue
        event_reason = _event_relevance_reason(evt, reason)
        evidence.append(
            _evidence_row(
                id_gen,
                case["case_id"],
                message_id,
                thread_id,
                eid,
                None,
                event_reason,
                added_at,
            )
        )
        involved = _parse_involved_entity_ids(evt.get("involved_entity_ids"))
        for ent_id in involved:
            ent = entities_by_id.get(ent_id)
            if not ent:
                continue
            if not _entity_matters(ent, case, kws):
                continue
            evidence.append(
                _evidence_row(
                    id_gen,
                    case["case_id"],
                    message_id,
                    thread_id,
                    eid,
                    ent_id,
                    (
                        f"{event_reason} Key entity {ent.get('normalized_value')} "
                        f"({ent.get('entity_type')})."
                    ),
                    added_at,
                )
            )


def _parse_involved_entity_ids(value: Any) -> set[str]:
    if isinstance(value, list):
        return {str(x) for x in value if x}
    if isinstance(value, str) and value.strip():
        try:
            p = json.loads(value)
            return {str(x) for x in p} if isinstance(p, list) else set()
        except json.JSONDecodeError:
            return set()
    return set()


def _evidence_row(
    id_gen, case_id, message_id, thread_id, event_id, entity_id, reason, added_at
) -> dict:
    return {
        "evidence_id": id_gen.next_evidence(),
        "case_id": case_id,
        "message_id": message_id,
        "thread_id": thread_id,
        "attachment_id": "",
        "event_id": event_id or "",
        "entity_id": entity_id or "",
        "relevance_reason": reason[:500],
        "added_by": "system",
        "added_at": added_at,
    }


def _person_label(email_field: str, by_email: dict[str, dict[str, str]]) -> str:
    email = flatten_email_field(email_field)
    if not email:
        return "Unknown"
    norm, _ = resolve_person_from_email(email, by_email)
    return norm or email.split("@")[0].replace(".", " ").title()


def _relevance_reason(
    row: pd.Series,
    case: dict,
    kws: list[str],
    combined_text: str,
    keyword_score: float,
    by_email: dict[str, dict[str, str]],
) -> str:
    message_id = safe_str(row.get("message_id"))
    subject = safe_str(row.get("subject"))[:80]
    from_label = _person_label(row.get("from_email"), by_email)
    to_label = _person_label(row.get("to_email"), by_email)
    hits = [k for k in kws if k.lower() in combined_text]
    category = case.get("case_category", "")

    if hits:
        topic = hits[0]
        if len(hits) > 1:
            topic = f"{hits[0]} and {hits[1]}"
        return (
            f"{from_label} discussed {topic} with {to_label} regarding {category}. "
            f"Subject: {subject}. [{message_id}]"
        )
    if keyword_score > 0:
        return (
            f"{from_label} corresponded with {to_label} on a partial {category} match. "
            f"Subject: {subject}. [{message_id}]"
        )
    return (
        f"{from_label} communicated with {to_label} on {category} chain context. "
        f"Subject: {subject}. [{message_id}]"
    )


def _event_relevance_reason(evt: dict, base_reason: str) -> str:
    mid = safe_str(evt.get("source_message_id"))
    etype = safe_str(evt.get("event_type"))
    desc = safe_str(evt.get("event_description"))[:120]
    if desc:
        return f"{etype} event: {desc}"
    return f"{etype} event detected for message [{mid}]. {base_reason[:180]}"


def _entity_matters(ent: dict, case: dict, kws: list[str]) -> bool:
    if ent.get("entity_type") == "Money" and case.get("case_category") == "Invoice Dispute":
        return True
    if ent.get("entity_type") == "Person" and ent.get("participant_id"):
        return True
    return False
