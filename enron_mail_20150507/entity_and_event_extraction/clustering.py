

from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Any

import pandas as pd

from .config import (
    CASE_TEMPLATES,
    CLUSTER_MIN_SCORE,
    EVIDENCE_MIN_SCORE,
    KEYWORD_TOPIC_FLOOR,
    MAX_CHAIN_GAP_DAYS,
    MIN_CHAIN_EVENTS,
    MIN_CHAIN_MESSAGES,
    MIN_DISTINCT_PARTICIPANTS,
)
from .data_loaders import build_person_identity_index, clean_email, flatten_email_field, resolve_person_from_email, same_person
from .pipeline_helpers import IdGenerator, now_utc, parse_date, safe_str


def _parse_entity_ids(value: Any) -> set[str]:
    if isinstance(value, list):
        return {str(x) for x in value if x}
    if isinstance(value, str) and value.strip():
        try:
            p = json.loads(value)
            return {str(x) for x in p} if isinstance(p, list) else set()
        except json.JSONDecodeError:
            return {v.strip() for v in value.split(",") if v.strip()}
    return set()


def _participant_pair(
    from_email: str,
    to_email: str,
    by_email: dict | None = None,
    identity_index: dict[str, str] | None = None,
) -> tuple[str, str]:
    a = flatten_email_field(from_email)
    b = flatten_email_field(to_email)
    if not a or not b or "@" not in a or "@" not in b:
        return tuple()
    if a == b:
        return tuple()
    if by_email and same_person(a, b, by_email, identity_index):
        return tuple()
    return tuple(sorted([a, b]))


def _person_key(
    email: str,
    by_email: dict | None,
    identity_index: dict[str, str] | None,
) -> str:
    """Resolve an email to a canonical person key (participant_id or identity key)."""
    email = flatten_email_field(safe_str(email))
    if not email or "@" not in email:
        return ""
    if identity_index and email in identity_index:
        return identity_index[email]
    if by_email and email in by_email:
        return by_email[email].get("participant_id") or email
    return email


def _distinct_participants(
    group: pd.DataFrame,
    by_email: dict | None = None,
    identity_index: dict[str, str] | None = None,
) -> int:
    keys: set[str] = set()
    for _, r in group.iterrows():
        for field in (r.get("from_email"), r.get("to_email")):
            key = _person_key(field, by_email, identity_index)
            if key:
                keys.add(key)
    return len(keys)


def _merge_events_messages(events: list[dict], message_df: pd.DataFrame) -> pd.DataFrame:
    msg = message_df.set_index("message_id", drop=False)
    rows = []
    for e in events:
        mid = safe_str(e.get("source_message_id"))
        if mid not in msg.index:
            continue
        m = msg.loc[mid]
        rows.append(
            {
                **e,
                "from_email": safe_str(m.get("from_email")),
                "to_email": safe_str(m.get("to_email")),
                "date_utc": safe_str(m.get("date_utc")),
                "thread_id_msg": safe_str(m.get("thread_id")),
            }
        )
    return pd.DataFrame(rows)


def _dialogue_ratio(msgs: pd.DataFrame) -> float:
    if len(msgs) < 2:
        return 0.0
    msgs = msgs.sort_values("date_utc")
    hits = 0
    prev = None
    for _, row in msgs.iterrows():
        if prev is not None:
            prev_to = safe_str(prev.get("to_email")).lower()
            cur_from = clean_email(row.get("from_email"))
            if cur_from and cur_from in prev_to:
                hits += 1
        prev = row
    return hits / (len(msgs) - 1)


def _topic_score(group: pd.DataFrame, keywords: list[str]) -> float:
    if group["thread_id_msg"].nunique() == 1:
        return 1.0
    kws = [k.lower() for k in keywords]
    texts = [safe_str(x).lower() for x in group.get("event_description", [])]
    if len(texts) < 2:
        combined = " ".join(texts)
        return sum(1 for k in kws if k in combined) / max(len(kws), 1)

    scores: list[float] = []
    for i in range(len(texts) - 1):
        for j in range(i + 1, len(texts)):
            union = {k for k in kws if k in texts[i] or k in texts[j]}
            if not union:
                scores.append(0.0)
                continue
            shared = sum(1 for k in kws if k in texts[i] and k in texts[j])
            scores.append(shared / len(union))
    return sum(scores) / len(scores) if scores else 0.0


def _time_score_and_splits(group: pd.DataFrame) -> tuple[float, list[pd.DataFrame]]:
    group = group.copy()
    group["_dt"] = group["date_utc"].apply(lambda x: parse_date(x))
    group = group.dropna(subset=["_dt"]).sort_values("_dt")
    if group.empty:
        return 0.4, [group]

    subchains: list[pd.DataFrame] = []
    current = [group.iloc[0]]
    for i in range(1, len(group)):
        gap = (group.iloc[i]["_dt"] - group.iloc[i - 1]["_dt"]).days
        if gap > MAX_CHAIN_GAP_DAYS:
            subchains.append(pd.DataFrame(current))
            current = [group.iloc[i]]
        else:
            current.append(group.iloc[i])
    subchains.append(pd.DataFrame(current))

    max_gap = 0
    dts = group["_dt"].tolist()
    for i in range(1, len(dts)):
        max_gap = max(max_gap, (dts[i] - dts[i - 1]).days)
    tscore = 1.0 if max_gap <= MAX_CHAIN_GAP_DAYS else 0.4
    return tscore, subchains


def _cluster_metrics(group: pd.DataFrame, template_keywords: list[str]) -> dict[str, float]:
    pairs = set()
    for _, r in group.iterrows():
        p = _participant_pair(r.get("from_email", ""), r.get("to_email", ""))
        if len(p) == 2:
            pairs.add(p)
    n_pairs = len(pairs)
    if n_pairs <= 1:
        participant_score = 1.0
    elif n_pairs == 2:
        participant_score = 0.6
    else:
        participant_score = 0.2

    dialogue = _dialogue_ratio(group)
    topic = _topic_score(group, template_keywords)
    time_score, _ = _time_score_and_splits(group)

    cluster_score = (
        participant_score * 0.25
        + dialogue * 0.30
        + topic * 0.25
        + time_score * 0.20
    )
    return {
        "cluster_score": round(cluster_score, 3),
        "dialogue_ratio": round(dialogue, 3),
        "participant_score": participant_score,
        "topic_score": topic,
        "time_score": time_score,
    }


def _template_keyword_score(
    group: pd.DataFrame,
    template: dict,
    message_df: pd.DataFrame,
) -> float:
    from .pipeline_helpers import compute_keyword_score

    kws = template["allegation_keywords"]
    bodies = []
    for mid in group["source_message_id"].astype(str).unique():
        m = message_df[message_df["message_id"].astype(str) == mid]
        if not m.empty:
            bodies.append(safe_str(m.iloc[0].get("effective_body")).lower())
            bodies.append(safe_str(m.iloc[0].get("subject")).lower())
    combined = " ".join(bodies)
    kws_lower = [k.lower() for k in kws]
    hits = sum(1 for k in kws_lower if k in combined)
    return max(compute_keyword_score(combined, kws_lower), hits / max(len(kws_lower), 1))


def _template_relevance(
    group: pd.DataFrame,
    template: dict,
    message_df: pd.DataFrame,
) -> float:
    keyword_score = _template_keyword_score(group, template, message_df)

    incident = parse_date(template["incident_date"])
    times = [parse_date(d) for d in group["date_utc"]]
    times = [t for t in times if t]
    if times and incident:
        avg_days = sum(abs((t - incident).days) for t in times) / len(times)
        if avg_days <= 7:
            time_score = 1.0
        elif avg_days <= 30:
            time_score = 0.7
        elif avg_days <= 90:
            time_score = 0.4
        else:
            time_score = 0.1
    else:
        time_score = 0.1

    metrics = _cluster_metrics(group, template["allegation_keywords"])
    person_score = metrics["participant_score"]
    if _dialogue_ratio(group) >= 0.3:
        person_score = max(person_score, 1.0)
    elif group["source_message_id"].nunique() >= 2:
        person_score = max(person_score, 0.7)

    return 0.40 * keyword_score + 0.35 * person_score + 0.25 * time_score


def dialogue_ratio_high(group: pd.DataFrame) -> bool:
    return _dialogue_ratio(group) >= 0.3


def _email_local_name(email_field: str, by_email: dict | None = None) -> str:
    email = flatten_email_field(email_field)
    if not email or "@" not in email:
        return ""
    if by_email:
        norm, _ = resolve_person_from_email(email, by_email)
        if norm and "@" not in norm:
            return norm
    local = email.split("@")[0]
    return local.replace(".", " ").replace("_", " ").title()


def _auto_case_name(group: pd.DataFrame, top_keyword: str, by_email: dict | None = None) -> str:
    names: list[str] = []
    for _, r in group.iterrows():
        for field in (r.get("from_email"), r.get("to_email")):
            name = _email_local_name(safe_str(field), by_email)
            if name and name not in names:
                names.append(name)
    p1 = names[0] if names else "Unknown"
    p2 = names[1] if len(names) > 1 else "Unknown"
    if p1.lower() == p2.lower():
        p2 = "Counterparty"
    return f"{p1}-{p2} {top_keyword.title()}"


def _group_template_fit(
    group: pd.DataFrame,
    template: dict,
    message_df: pd.DataFrame,
) -> tuple[dict[str, float], float, float]:
    """Return (metrics, keyword_score, relevance) for a group against one template."""
    metrics = _cluster_metrics(group, template["allegation_keywords"])
    keyword_score = _template_keyword_score(group, template, message_df)
    relevance = _template_relevance(group, template, message_df)
    return metrics, keyword_score, relevance


def _template_accepts(
    metrics: dict[str, float], keyword_score: float, relevance: float
) -> bool:
    """A group fits a template only if it clusters, is on-topic, and is relevant.

    The previous logic used max(relevance, cluster_score), which let a chain with
    no real keyword/topic overlap inherit the category from cluster_score alone.
    We now require the topic floor and relevance independently.
    """
    return (
        metrics["cluster_score"] >= CLUSTER_MIN_SCORE
        and keyword_score >= KEYWORD_TOPIC_FLOOR
        and relevance >= EVIDENCE_MIN_SCORE
    )


def _pick_best_template(
    group: pd.DataFrame,
    message_df: pd.DataFrame,
) -> tuple[dict | None, dict[str, float] | None, float]:
    """Return (template, metrics, relevance) for the single best-matching category."""
    best_template: dict | None = None
    best_metrics: dict[str, float] | None = None
    best_rel = 0.0

    for template in CASE_TEMPLATES:
        metrics, keyword_score, rel = _group_template_fit(group, template, message_df)
        if not _template_accepts(metrics, keyword_score, rel):
            continue
        if rel > best_rel:
            best_rel = rel
            best_template = template
            best_metrics = metrics

    return best_template, best_metrics, best_rel


def _chain_within_template_dates(sub: pd.DataFrame, template: dict) -> bool:
    """Reject chains whose dates fall entirely outside the template window."""
    range_start = parse_date(template.get("date_range_start", ""))
    range_end = parse_date(template.get("date_range_end", ""))
    dts = [parse_date(d) for d in sub["date_utc"] if parse_date(d)]
    if not dts:
        return False
    chain_start = min(dts)
    chain_end = max(dts)
    if range_start and chain_end < range_start:
        return False
    if range_end and chain_start > range_end:
        return False
    return True


def _create_case_from_group(
    group: pd.DataFrame,
    template: dict,
    metrics: dict[str, float],
    message_df: pd.DataFrame,
    id_gen: IdGenerator,
    created: str,
    detected_by: str,
    assigned_events: set[str],
    by_email: dict | None = None,
    identity_index: dict[str, str] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, dict[str, Any]]]:
    event_ids = [safe_str(e) for e in group["event_id"].tolist()]
    unassigned = [eid for eid in event_ids if eid and eid not in assigned_events]
    if len(unassigned) < MIN_CHAIN_EVENTS:
        return None, {}

    sub = group[group["event_id"].astype(str).isin(unassigned)]
    if not _chain_within_template_dates(sub, template):
        return None, {}

    message_count = int(sub["source_message_id"].nunique())
    if message_count < MIN_CHAIN_MESSAGES:
        return None, {}

    n_participants = _distinct_participants(sub, by_email, identity_index)
    if n_participants < MIN_DISTINCT_PARTICIPANTS:
        return None, {}

    if metrics.get("dialogue_ratio", 0) <= 0 and n_participants < MIN_DISTINCT_PARTICIPANTS:
        return None, {}

    case_id = id_gen.next_case()
    dts = [parse_date(d) for d in sub["date_utc"] if parse_date(d)]
    date_start = min(dts).date().isoformat() if dts else ""
    date_end = max(dts).date().isoformat() if dts else ""

    top_kw = template["allegation_keywords"][0]
    if metrics["cluster_score"] >= 0.70 and metrics.get("dialogue_ratio", 0) > 0:
        chain_status = "Confirmed"
    elif metrics["cluster_score"] >= CLUSTER_MIN_SCORE:
        chain_status = "Needs Review"
    else:
        return None, {}

    case_row = {
        "case_id": case_id,
        "case_category": template["case_category"],
        "case_name": _auto_case_name(sub, top_kw, by_email),
        "allegation_keywords": json.dumps(template["allegation_keywords"]),
        "incident_date": template["incident_date"],
        "date_range_start": template["date_range_start"],
        "date_range_end": template["date_range_end"],
        "case_status": "Active",
        "priority": template["priority"],
        "created_by": "system",
        "created_at": created,
        "updated_at": created,
        "date_start": date_start,
        "date_end": date_end,
        "cluster_score": metrics["cluster_score"],
        "dialogue_ratio": metrics["dialogue_ratio"],
        "chain_status": chain_status,
        "detected_by": detected_by,
        "message_count": message_count,
        "event_count": len(unassigned),
    }

    assignments: dict[str, dict[str, Any]] = {}
    sub_sorted = sub.copy()
    sub_sorted["_sort_ts"] = sub_sorted["date_utc"].astype(str)
    sub_sorted = sub_sorted.sort_values("_sort_ts")
    for pos, (_, erow) in enumerate(sub_sorted.iterrows(), start=1):
        eid = safe_str(erow["event_id"])
        if not eid:
            continue
        assignments[eid] = {
            "event_chain_id": case_id,
            "chain_position": pos,
        }
        assigned_events.add(eid)

    return case_row, assignments


def run_clustering(
    events: list[dict],
    message_df: pd.DataFrame,
    id_gen: IdGenerator,
    by_email: dict[str, dict[str, str]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """
    Returns (case_rows, event_id -> {event_chain_id, chain_position}).
    One row per discovered chain; multiple rows may share the same case_category.
    """
    if not events:
        return [], {}

    ev_df = _merge_events_messages(events, message_df)
    if ev_df.empty:
        return [], {}

    case_rows: list[dict[str, Any]] = []
    event_assignments: dict[str, dict[str, Any]] = {}
    assigned_events: set[str] = set()
    created = now_utc()
    by_email = by_email or {}
    identity_index = build_person_identity_index(by_email) if by_email else {}

    def try_add_group(group: pd.DataFrame, detected_by: str) -> None:
        template, metrics, _rel = _pick_best_template(group, message_df)
        if not template or not metrics:
            return
        case_row, assignments = _create_case_from_group(
            group,
            template,
            metrics,
            message_df,
            id_gen,
            created,
            detected_by,
            assigned_events,
            by_email,
            identity_index,
        )
        if case_row:
            case_rows.append(case_row)
            event_assignments.update(assignments)

    pair_groups: dict[tuple, list[int]] = defaultdict(list)
    for idx, row in ev_df.iterrows():
        p = _participant_pair(
            row.get("from_email", ""),
            row.get("to_email", ""),
            by_email,
            identity_index,
        )
        if len(p) == 2:
            pair_groups[p].append(idx)

    for _pair, indices in pair_groups.items():
        group = ev_df.loc[indices]
        for _thread_id, tg in group.groupby("thread_id_msg"):
            _, subchains = _time_score_and_splits(tg)
            for sub in subchains:
                if sub.empty or len(sub) < 2:
                    continue
                try_add_group(sub, "clustering")

    if not case_rows and len(ev_df) >= 2:
        for _thread_id, tg in ev_df.groupby("thread_id_msg"):
            if len(tg) < 2:
                continue
            try_add_group(tg, "thread_id")
            if case_rows:
                break

    if not case_rows and len(ev_df) >= 2:
        for template in CASE_TEMPLATES:
            kws = [k.lower() for k in template["allegation_keywords"]]

            def _row_hits(row: pd.Series) -> bool:
                text = safe_str(row.get("event_description")).lower()
                mid = safe_str(row.get("source_message_id"))
                m = message_df[message_df["message_id"].astype(str) == mid]
                if not m.empty:
                    text += " " + safe_str(m.iloc[0].get("effective_body")).lower()
                    text += " " + safe_str(m.iloc[0].get("subject")).lower()
                return any(k in text for k in kws)

            matching = ev_df[ev_df.apply(_row_hits, axis=1)]
            if len(matching) < 2:
                continue
            _, subchains = _time_score_and_splits(matching)
            for sub in subchains:
                if sub.empty or len(sub) < 2:
                    continue
                metrics, keyword_score, rel = _group_template_fit(sub, template, message_df)
                if not _template_accepts(metrics, keyword_score, rel):
                    continue
                case_row, assignments = _create_case_from_group(
                    sub,
                    template,
                    metrics,
                    message_df,
                    id_gen,
                    created,
                    "clustering",
                    assigned_events,
                    by_email,
                    identity_index,
                )
                if case_row:
                    case_rows.append(case_row)
                    event_assignments.update(assignments)
                    break
            if case_rows:
                break

    if not case_rows:
        for template in CASE_TEMPLATES:
            kws = [k.lower() for k in template["allegation_keywords"]]
            hit_idx: list[int] = []
            for idx, row in ev_df.iterrows():
                text = safe_str(row.get("event_description")).lower()
                mid = safe_str(row.get("source_message_id"))
                m = message_df[message_df["message_id"].astype(str) == mid]
                if not m.empty:
                    text += " " + safe_str(m.iloc[0].get("effective_body")).lower()
                    text += " " + safe_str(m.iloc[0].get("subject")).lower()
                if any(k in text for k in kws):
                    hit_idx.append(idx)
            if len(hit_idx) < 2:
                continue
            group = ev_df.loc[hit_idx]
            _, subchains = _time_score_and_splits(group)
            for sub in subchains:
                if sub.empty or len(sub) < 2:
                    continue
                metrics, keyword_score, rel = _group_template_fit(sub, template, message_df)
                if not _template_accepts(metrics, keyword_score, rel):
                    continue
                case_row, assignments = _create_case_from_group(
                    sub,
                    template,
                    metrics,
                    message_df,
                    id_gen,
                    created,
                    "clustering",
                    assigned_events,
                    by_email,
                    identity_index,
                )
                if case_row:
                    case_rows.append(case_row)
                    event_assignments.update(assignments)

    categories = {c["case_category"] for c in case_rows}
    print(
        f"Clustering: created {len(case_rows)} case chains from {len(events)} events "
        f"({len(categories)} categories)"
    )
    return case_rows, event_assignments
