


import json
import re
from collections import defaultdict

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


def _parse_entity_ids(value):
    if isinstance(value, list):
        result = set()
        for x in value:
            if x:
                result.add(str(x))
        return result
    if isinstance(value, str) and value.strip():
        try:
            p = json.loads(value)
            if isinstance(p, list):
                result = set()
                for x in p:
                    result.add(str(x))
                return result
            return set()
        except json.JSONDecodeError:
            result = set()
            for v in value.split(","):
                v = v.strip()
                if v:
                    result.add(v)
            return result
    return set()


def _participant_pair(from_email, to_email, by_email=None, identity_index=None):
    a = flatten_email_field(from_email)
    b = flatten_email_field(to_email)
    if not a or not b or "@" not in a or "@" not in b:
        return tuple()
    if a == b:
        return tuple()
    if by_email and same_person(a, b, by_email, identity_index):
        return tuple()
    return tuple(sorted([a, b]))


def _person_key(email, by_email, identity_index):
    """Resolve an email to a canonical person key (participant_id or identity key)."""
    email = flatten_email_field(safe_str(email))
    if not email or "@" not in email:
        return ""
    if identity_index and email in identity_index:
        return identity_index[email]
    if by_email and email in by_email:
        return by_email[email].get("participant_id") or email
    return email


def _distinct_participants(group, by_email=None, identity_index=None):
    keys = set()
    for _, r in group.iterrows():
        for field in (r.get("from_email"), r.get("to_email")):
            key = _person_key(field, by_email, identity_index)
            if key:
                keys.add(key)
    return len(keys)


def _merge_events_messages(events, message_df):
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


def _dialogue_ratio(msgs):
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


def _topic_score(group, keywords):
    if group["thread_id_msg"].nunique() == 1:
        return 1.0
    kws = []
    for k in keywords:
        kws.append(k.lower())
    texts = []
    for x in group.get("event_description", []):
        texts.append(safe_str(x).lower())
    if len(texts) < 2:
        combined = " ".join(texts)
        hit_count = 0
        for k in kws:
            if k in combined:
                hit_count += 1
        return hit_count / max(len(kws), 1)

    scores = []
    for i in range(len(texts) - 1):
        for j in range(i + 1, len(texts)):
            union = set()
            for k in kws:
                if k in texts[i] or k in texts[j]:
                    union.add(k)
            if not union:
                scores.append(0.0)
                continue
            shared = 0
            for k in kws:
                if k in texts[i] and k in texts[j]:
                    shared += 1
            scores.append(shared / len(union))
    if scores:
        return sum(scores) / len(scores)
    return 0.0


def _time_score_and_splits(group):
    group = group.copy()
    group["_dt"] = group["date_utc"].apply(lambda x: parse_date(x))
    group = group.dropna(subset=["_dt"]).sort_values("_dt")
    if group.empty:
        return 0.4, [group]

    subchains = []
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
    if max_gap <= MAX_CHAIN_GAP_DAYS:
        tscore = 1.0
    else:
        tscore = 0.4
    return tscore, subchains


def _cluster_metrics(group, template_keywords):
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


def _template_keyword_score(group, template, message_df):
    from .pipeline_helpers import compute_keyword_score

    kws = template["allegation_keywords"]
    bodies = []
    for mid in group["source_message_id"].astype(str).unique():
        m = message_df[message_df["message_id"].astype(str) == mid]
        if not m.empty:
            bodies.append(safe_str(m.iloc[0].get("effective_body")).lower())
            bodies.append(safe_str(m.iloc[0].get("subject")).lower())
    combined = " ".join(bodies)
    kws_lower = []
    for k in kws:
        kws_lower.append(k.lower())
    hits = 0
    for k in kws_lower:
        if k in combined:
            hits += 1
    return max(compute_keyword_score(combined, kws_lower), hits / max(len(kws_lower), 1))


def _template_relevance(group, template, message_df):
    keyword_score = _template_keyword_score(group, template, message_df)

    incident = parse_date(template["incident_date"])
    times = []
    for d in group["date_utc"]:
        t = parse_date(d)
        if t:
            times.append(t)
    if times and incident:
        total_days = 0
        for t in times:
            total_days += abs((t - incident).days)
        avg_days = total_days / len(times)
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


def dialogue_ratio_high(group):
    return _dialogue_ratio(group) >= 0.3


def _email_local_name(email_field, by_email=None):
    email = flatten_email_field(email_field)
    if not email or "@" not in email:
        return ""
    if by_email:
        norm, _ = resolve_person_from_email(email, by_email)
        if norm and "@" not in norm:
            return norm
    local = email.split("@")[0]
    return local.replace(".", " ").replace("_", " ").title()


def _auto_case_name(group, top_keyword, by_email=None):
    names = []
    for _, r in group.iterrows():
        for field in (r.get("from_email"), r.get("to_email")):
            name = _email_local_name(safe_str(field), by_email)
            if name and name not in names:
                names.append(name)
    if names:
        p1 = names[0]
    else:
        p1 = "Unknown"
    if len(names) > 1:
        p2 = names[1]
    else:
        p2 = "Unknown"
    if p1.lower() == p2.lower():
        p2 = "Counterparty"
    return f"{p1}-{p2} {top_keyword.title()}"


def _group_template_fit(group, template, message_df):
    """Return (metrics, keyword_score, relevance) for a group against one template."""
    metrics = _cluster_metrics(group, template["allegation_keywords"])
    keyword_score = _template_keyword_score(group, template, message_df)
    relevance = _template_relevance(group, template, message_df)
    return metrics, keyword_score, relevance


def _template_accepts(metrics, keyword_score, relevance):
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


def _pick_best_template(group, message_df):
    """Return (template, metrics, relevance) for the single best-matching category."""
    best_template = None
    best_metrics = None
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


def _chain_within_template_dates(sub, template):
    """Reject chains whose dates fall entirely outside the template window."""
    range_start = parse_date(template.get("date_range_start", ""))
    range_end = parse_date(template.get("date_range_end", ""))
    dts = []
    for d in sub["date_utc"]:
        parsed = parse_date(d)
        if parsed:
            dts.append(parsed)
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
    group,
    template,
    metrics,
    message_df,
    id_gen,
    created,
    detected_by,
    assigned_events,
    by_email=None,
    identity_index=None,
):
    event_ids = []
    for e in group["event_id"].tolist():
        event_ids.append(safe_str(e))
    unassigned = []
    for eid in event_ids:
        if eid and eid not in assigned_events:
            unassigned.append(eid)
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
    dts = []
    for d in sub["date_utc"]:
        parsed = parse_date(d)
        if parsed:
            dts.append(parsed)
    if dts:
        date_start = min(dts).date().isoformat()
        date_end = max(dts).date().isoformat()
    else:
        date_start = ""
        date_end = ""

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

    assignments = {}
    sub_sorted = sub.copy()
    sub_sorted["_sort_ts"] = sub_sorted["date_utc"].astype(str)
    sub_sorted = sub_sorted.sort_values("_sort_ts")
    pos = 1
    for _, erow in sub_sorted.iterrows():
        eid = safe_str(erow["event_id"])
        if not eid:
            continue
        assignments[eid] = {
            "event_chain_id": case_id,
            "chain_position": pos,
        }
        assigned_events.add(eid)
        pos += 1

    return case_row, assignments


def run_clustering(events, message_df, id_gen, by_email=None):
    """
    Returns (case_rows, event_id -> {event_chain_id, chain_position}).
    One row per discovered chain; multiple rows may share the same case_category.
    """
    if not events:
        return [], {}

    ev_df = _merge_events_messages(events, message_df)
    if ev_df.empty:
        return [], {}

    case_rows = []
    event_assignments = {}
    assigned_events = set()
    created = now_utc()
    if not by_email:
        by_email = {}
    if by_email:
        identity_index = build_person_identity_index(by_email)
    else:
        identity_index = {}

    def try_add_group(group, detected_by):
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

    pair_groups = defaultdict(list)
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
            kws = []
            for k in template["allegation_keywords"]:
                kws.append(k.lower())

            def _row_hits(row):
                text = safe_str(row.get("event_description")).lower()
                mid = safe_str(row.get("source_message_id"))
                m = message_df[message_df["message_id"].astype(str) == mid]
                if not m.empty:
                    text += " " + safe_str(m.iloc[0].get("effective_body")).lower()
                    text += " " + safe_str(m.iloc[0].get("subject")).lower()
                for k in kws:
                    if k in text:
                        return True
                return False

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
            kws = []
            for k in template["allegation_keywords"]:
                kws.append(k.lower())
            hit_idx = []
            for idx, row in ev_df.iterrows():
                text = safe_str(row.get("event_description")).lower()
                mid = safe_str(row.get("source_message_id"))
                m = message_df[message_df["message_id"].astype(str) == mid]
                if not m.empty:
                    text += " " + safe_str(m.iloc[0].get("effective_body")).lower()
                    text += " " + safe_str(m.iloc[0].get("subject")).lower()
                matched = False
                for k in kws:
                    if k in text:
                        matched = True
                        break
                if matched:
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

    categories = set()
    for c in case_rows:
        categories.add(c["case_category"])
    print(
        f"Clustering: created {len(case_rows)} case chains from {len(events)} events "
        f"({len(categories)} categories)"
    )
    return case_rows, event_assignments
