from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

try:
    # When run as a module inside a package
    from . import extracting
except Exception:
    # When executed as a script from the command line
    import extracting

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BODY_MAX_CHARS = 500
SNIPPET_MAX_CHARS = 200
SUMMARY_MAX_CHARS = 120
NOTE_MAX_CHARS = 120


def _safe_str(val: Any) -> str:
    if val is None:
        return ""
    try:
        if pd.isnull(val):
            return ""
    except Exception:
        pass
    return str(val).strip()


def _parse_timestamp(ts: Any) -> datetime | None:
    if ts is None:
        return None
    try:
        if pd.isnull(ts):
            return None
    except Exception:
        pass
    if isinstance(ts, datetime):
        return ts
    if isinstance(ts, pd.Timestamp):
        return ts.to_pydatetime()
    try:
        result = pd.to_datetime(ts)
        if pd.isnull(result):
            return None
        return result.to_pydatetime()
    except Exception:
        return None


def _fmt_dt(dt: datetime | None) -> str:
    if dt is None:
        return "Unknown date"
    try:
        return dt.strftime("%Y-%m-%d %H:%M UTC")
    except Exception:
        return "Unknown date"


def _fmt_period(dt: datetime | None) -> str:
    if dt is None:
        return "Unknown date"
    try:
        return dt.strftime("%B %d, %Y")
    except Exception:
        return "Unknown date"


def _parse_list_field(val: Any) -> list[str]:
    if val is None:
        return []
    try:
        if pd.isnull(val):
            return []
    except Exception:
        pass
    if isinstance(val, list):
        return [_safe_str(v) for v in val if _safe_str(v)]
    v = _safe_str(val)
    if not v:
        return []
    try:
        parsed = json.loads(v)
        if isinstance(parsed, list):
            return [_safe_str(x) for x in parsed if _safe_str(x)]
    except Exception:
        pass
    if (v.startswith("{") and v.endswith("}")) or (v.startswith("[") and v.endswith("]")):
        inner = v[1:-1]
        return [x.strip().strip("\"'") for x in inner.split(",") if x.strip()]
    return [x.strip().strip("\"'") for x in v.split(",") if x.strip()]


def _trunc(text: Any, max_chars: int) -> str:
    t = _safe_str(text)
    t = " ".join(t.split())
    return (t[:max_chars] + "…") if len(t) > max_chars else t


def _resolve_pdf_path(att_record: dict, att_roots: list[str]) -> str:
    direct = _safe_str(att_record.get("pdf_path", ""))
    if direct and Path(direct).exists():
        return direct
    fname = _safe_str(att_record.get("pdf_filename") or att_record.get("attachment_name", ""))
    if fname:
        for root in att_roots:
            try:
                for found in Path(root).rglob(fname):
                    return str(found)
            except Exception:
                continue
    return direct


def _build_evidence_map(
    evidence_df: pd.DataFrame,
    msgs_df: pd.DataFrame,
    atts_df: pd.DataFrame,
    att_roots: list[str],
) -> dict[str, dict]:
    result: dict[str, dict] = defaultdict(lambda: {"message_citations": [], "attachment_citations": []})
    if evidence_df.empty:
        return result

    msg_lookup: dict[str, Any] = {}
    if not msgs_df.empty:
        for _, row in msgs_df.iterrows():
            for key in ("message_id", "email_id"):
                k = _safe_str(row.get(key, ""))
                if k and k not in msg_lookup:
                    msg_lookup[k] = row

    att_lookup: dict[str, dict] = {}
    if not atts_df.empty:
        for _, row in atts_df.iterrows():
            aid = _safe_str(row.get("attachment_id", ""))
            if aid:
                rec = dict(row)
                rec["_pdf_path"] = _resolve_pdf_path(rec, att_roots)
                att_lookup[aid] = rec

    for _, ev_row in evidence_df.iterrows():
        event_id = _safe_str(ev_row.get("event_id", ""))
        src_table = _safe_str(ev_row.get("source_table", "")).lower()
        src_id = _safe_str(ev_row.get("source_id", ""))
        snippet = _trunc(ev_row.get("snippet", ""), SNIPPET_MAX_CHARS)
        relevance = float(ev_row["relevance_score"]) if pd.notna(ev_row.get("relevance_score")) else 0.0
        ev_id = _safe_str(ev_row.get("evidence_id", ev_row.get("id", "")))
        created_at = _fmt_dt(_parse_timestamp(ev_row.get("created_at")))

        is_msg = "message" in src_table or (not src_table and src_id in msg_lookup)
        is_att = "attach" in src_table or (not src_table and src_id in att_lookup)

        if not is_msg and not is_att and src_id in msg_lookup:
            is_msg = True

        if is_msg:
            m = msg_lookup.get(src_id, {})
            citation = {
                "evidence_id": ev_id,
                "source_id": src_id,
                "source_type": "message",
                "from": _safe_str(m.get("from") or m.get("email_sender") or m.get("sender_name", "")),
                "to": _safe_str(m.get("to") or m.get("email_to", "")),
                "cc": _safe_str(m.get("cc", "")),
                "bcc": _safe_str(m.get("bcc", "")),
                "email_subject": _safe_str(m.get("email_subject") or m.get("normalized_subject") or m.get("subject", "")),
                "body": _trunc(m.get("body_raw") or m.get("body") or m.get("email_body", ""), BODY_MAX_CHARS),
                "date": _fmt_dt(_parse_timestamp(m.get("email_date") or m.get("date"))),
                "thread_id": _safe_str(m.get("thread_id", "")),
                "snippet": snippet or _trunc(m.get("body_raw") or m.get("body", ""), SNIPPET_MAX_CHARS),
                "relevance_score": relevance,
                "created_at": created_at,
            }
            result[event_id]["message_citations"].append(citation)
            for aid in _parse_list_field(m.get("attachment_id") if hasattr(m, "get") else None):
                if aid and aid in att_lookup:
                    ad = att_lookup[aid]
                    result[event_id]["attachment_citations"].append({
                        "evidence_id": "",
                        "attachment_id": aid,
                        "source_type": "attachment",
                        "attachment_name": _safe_str(ad.get("attachment_name") or ad.get("pdf_filename", "")),
                        "pdf_path": _safe_str(ad.get("_pdf_path", "")),
                        "snippet": _trunc(ad.get("short_attachment_description", ""), SNIPPET_MAX_CHARS),
                        "email_id": _safe_str(ad.get("email_id", "")),
                        "relevance_score": 0.0,
                        "created_at": "",
                    })

        elif is_att:
            ad = att_lookup.get(src_id, {})
            citation = {
                "evidence_id": ev_id,
                "attachment_id": src_id,
                "source_type": "attachment",
                "attachment_name": _safe_str(ad.get("attachment_name") or ad.get("pdf_filename", "")),
                "pdf_path": _safe_str(ad.get("_pdf_path", ad.get("pdf_path", ""))),
                "snippet": snippet or _trunc(ad.get("short_attachment_description", ""), SNIPPET_MAX_CHARS),
                "email_id": _safe_str(ad.get("email_id", "")),
                "relevance_score": relevance,
                "created_at": created_at,
            }
            result[event_id]["attachment_citations"].append(citation)

    return result


def _build_entity_lookup(ents_df: pd.DataFrame) -> dict[str, dict]:
    lookup: dict[str, dict] = {}
    if ents_df.empty:
        return lookup
    for _, row in ents_df.iterrows():
        eid = _safe_str(row.get("entity_id", ""))
        if eid:
            lookup[eid] = {
                "canonical_name": _safe_str(row.get("canonical_name", "")),
                "entity_type": _safe_str(row.get("entity_type", "")),
                "aliases": _parse_list_field(row.get("aliases")),
            }
    return lookup


def _df_records(df: pd.DataFrame) -> list[dict]:
    if df is None or df.empty:
        return []
    records = []
    for row in df.to_dict(orient="records"):
        clean: dict = {}
        for k, v in row.items():
            if v is None:
                clean[k] = None
            else:
                try:
                    if pd.isna(v):
                        clean[k] = None
                        continue
                except Exception:
                    pass
                if isinstance(v, (pd.Timestamp, datetime)):
                    clean[k] = _fmt_dt(v.to_pydatetime() if isinstance(v, pd.Timestamp) else v)
                elif isinstance(v, float) and v == int(v):
                    clean[k] = int(v)
                else:
                    clean[k] = v
        records.append(clean)
    return records


def _build_analyst_notes_list(notes_df: pd.DataFrame) -> list[dict]:
    notes: list[dict] = []
    for row in _df_records(notes_df):
        note_txt = _safe_str(row.get("note_text", ""))
        if not note_txt or note_txt.startswith("MULTI-ENTITY ALERT"):
            continue
        notes.append({
            "note_id": _safe_str(row.get("note_id", "")),
            "case_id": _safe_str(row.get("case_id", "")),
            "analyst_id": _safe_str(row.get("analyst_id", "")),
            "chapter_num": row.get("chapter_num"),
            "chapter_label": _safe_str(row.get("chapter_label", "")),
            "note_text": note_txt,
            "linked_event_id": _safe_str(row.get("linked_event_id", "")) or None,
            "linked_evidence_id": _safe_str(row.get("linked_evidence_id", "")) or None,
            "created_at": row.get("created_at"),
        })
    return notes


def _build_evidence_links_list(evidence_df: pd.DataFrame) -> list[dict]:
    links: list[dict] = []
    for row in _df_records(evidence_df):
        links.append({
            "evidence_id": _safe_str(row.get("evidence_id", "")),
            "case_id": _safe_str(row.get("case_id", "")),
            "event_id": _safe_str(row.get("event_id", "")),
            "source_table": _safe_str(row.get("source_table", "")),
            "source_id": _safe_str(row.get("source_id", "")),
            "snippet": _safe_str(row.get("snippet", "")),
            "relevance_score": float(row["relevance_score"]) if row.get("relevance_score") is not None else None,
            "created_at": row.get("created_at"),
        })
    return links


def _collect_citation_ids(msg_cits: list[dict], att_cits: list[dict]) -> list[str]:
    ids: list[str] = []
    seen: set[str] = set()
    for mc in msg_cits:
        sid = _safe_str(mc.get("source_id", ""))
        if sid and sid not in seen:
            seen.add(sid)
            ids.append(sid)
    for ac in att_cits:
        aid = _safe_str(ac.get("attachment_id", ""))
        if aid and aid not in seen:
            seen.add(aid)
            ids.append(aid)
    return ids


def _build_citations_detail(timeline_events: list[dict]) -> list[dict]:
    detail: list[dict] = []
    seen: set[str] = set()
    for ev in timeline_events:
        for mc in ev.get("message_citations") or []:
            sid = _safe_str(mc.get("source_id", ""))
            if not sid or sid in seen:
                continue
            seen.add(sid)
            detail.append(dict(mc))
        for ac in ev.get("attachment_citations") or []:
            aid = _safe_str(ac.get("attachment_id", ""))
            if not aid or aid in seen:
                continue
            seen.add(aid)
            detail.append(dict(ac))
    return detail


def _build_layered_events(timeline_events: list[dict]) -> list[dict]:
    """Events with entities and citation IDs only (full citations live in citations_detail)."""
    layered: list[dict] = []
    for ev in timeline_events:
        entities = []
        for ent in ev.get("involved_entities") or []:
            entities.append({
                "entity_id": ent.get("entity_id", ""),
                "entity_type": ent.get("entity_type", ""),
                "canonical_name": ent.get("canonical_name", ""),
                "aliases": ent.get("aliases") or [],
            })
        layered.append({
            "event_id": ev["event_id"],
            "event_type": ev["event_type"],
            "timestamp": ev.get("timestamp"),
            "timestamp_start": ev.get("timestamp_start"),
            "timestamp_end": ev.get("timestamp_end"),
            "summary": ev.get("summary", ""),
            "confidence": ev.get("confidence"),
            "matched_keywords": ev.get("matched_keywords") or [],
            "entities": entities,
            "citations": _collect_citation_ids(
                ev.get("message_citations") or [],
                ev.get("attachment_citations") or [],
            ),
        })
    return layered


def _build_case_block(case_info: dict) -> dict:
    return {
        "case_id": _safe_str(case_info.get("case_id", "")),
        "case_name": _safe_str(case_info.get("case_name", "")),
        "description": _safe_str(case_info.get("description", "")),
        "status": _safe_str(case_info.get("status", "")),
        "date_range": {
            "start": _fmt_dt(_parse_timestamp(case_info.get("date_range_start"))),
            "end": _fmt_dt(_parse_timestamp(case_info.get("date_range_end"))),
        },
        "key_persons": _parse_list_field(case_info.get("key_persons")),
        "allegation_keywords": _parse_list_field(case_info.get("allegation_keywords")),
        "event_progression": _safe_str(case_info.get("event_progression", "")) or None,
        "created_at": case_info.get("created_at"),
        "updated_at": case_info.get("updated_at"),
    }


def _build_timeline_events(events_df: pd.DataFrame, evidence_map: dict, entity_lookup: dict) -> list[dict]:
    timeline: list[tuple] = []
    for _, row in events_df.iterrows():
        event_id = _safe_str(row.get("event_id", ""))
        ts = _parse_timestamp(row.get("timestamp"))
        ts_start = _parse_timestamp(row.get("timestamp_start"))
        ts_end = _parse_timestamp(row.get("timestamp_end"))
        eff_time = ts or ts_start

        ev = evidence_map.get(event_id, {"message_citations": [], "attachment_citations": []})
        msg_cits = ev["message_citations"]
        att_cits = ev["attachment_citations"]

        if eff_time is None and msg_cits:
            eff_time = _parse_timestamp(msg_cits[0].get("date"))

        entities: list[dict] = []
        for eid in _parse_list_field(row.get("involved_entity_ids")):
            ent = entity_lookup.get(eid)
            if ent:
                if len(ent["canonical_name"]) < 3:
                    continue
                entities.append({
                    "entity_id": eid,
                    "canonical_name": ent["canonical_name"],
                    "entity_type": ent["entity_type"],
                    "aliases": ent["aliases"],
                })
            elif eid:
                entities.append({
                    "entity_id": eid,
                    "canonical_name": eid,
                    "entity_type": "Unknown",
                    "aliases": [],
                })

        entry = {
            "event_id": event_id,
            "event_type": _safe_str(row.get("event_type", "Unknown")),
            "timestamp": _fmt_dt(eff_time),
            "timestamp_raw": None if eff_time is None else str(eff_time),
            "timestamp_start": _fmt_dt(ts_start),
            "timestamp_end": _fmt_dt(ts_end),
            "summary": _safe_str(row.get("summary", "")),
            "confidence": float(row["confidence"]) if pd.notna(row.get("confidence")) else 0.0,
            "matched_keywords": _parse_list_field(row.get("matched_keywords")),
            "involved_participants": _parse_list_field(row.get("involved_participants")),
            "involved_entities": entities,
            "message_citations": msg_cits,
            "attachment_citations": att_cits,
            "total_evidence_count": len(msg_cits) + len(att_cits),
        }
        timeline.append((eff_time, entry))

    timeline.sort(key=lambda x: (x[0] is None, x[0]))
    return [e for _, e in timeline]


def _build_narrative(case_info: dict, timeline_events: list[dict], notes_df: pd.DataFrame) -> list[dict]:
    paragraphs: list[dict] = []

    name = _safe_str(case_info.get("case_name", "Unknown Case"))
    status = _safe_str(case_info.get("status", ""))
    d_start = _fmt_period(_parse_timestamp(case_info.get("date_range_start")))
    d_end = _fmt_period(_parse_timestamp(case_info.get("date_range_end")))

    paragraphs.append({
        "paragraph": 0,
        "section": "Introduction",
        "period": f"{d_start} – {d_end}",
        "text": f"Case '{name}' ({status}): {len(timeline_events)} events from {d_start} to {d_end}.",
        "key_persons": _parse_list_field(case_info.get("key_persons")),
        "description": _safe_str(case_info.get("description", "")),
        "citations": [],
        "evidence": [],
    })

    notes_by_event: dict[str, list[dict]] = defaultdict(list)
    if notes_df is not None and not notes_df.empty:
        for _, nr in notes_df.iterrows():
            eid = _safe_str(nr.get("linked_event_id", ""))
            note_txt = _safe_str(nr.get("note_text", ""))
            if not eid or not note_txt:
                continue
            if note_txt.startswith("MULTI-ENTITY ALERT"):
                continue
            notes_by_event[eid].append({
                "chapter_label": _safe_str(nr.get("chapter_label", "")),
                "note_text": _trunc(note_txt, NOTE_MAX_CHARS),
            })

    for i, ev in enumerate(timeline_events):
        event_id = ev["event_id"]
        event_type = ev["event_type"]
        period = _fmt_period(_parse_timestamp(ev.get("timestamp_raw") or ev.get("timestamp")))

        summary_short = _trunc(ev["summary"], SUMMARY_MAX_CHARS)
        text = f"[{period}] {event_type}: {summary_short}"

        citation_ids: list[str] = []
        seen: set[str] = set()
        for mc in ev["message_citations"]:
            sid = mc.get("source_id", "")
            if sid and sid not in seen:
                seen.add(sid); citation_ids.append(sid)
        for ac in ev["attachment_citations"]:
            aid = ac.get("attachment_id", "")
            if aid and aid not in seen:
                seen.add(aid); citation_ids.append(aid)

        evidence_summary: list[dict] = []
        for mc in ev["message_citations"]:
            evidence_summary.append({
                "type": "message",
                "id": mc.get("source_id", ""),
                "from": mc.get("from", ""),
                "to": mc.get("to", ""),
                "email_subject": mc.get("email_subject", ""),
                "date": mc.get("date", ""),
                "snippet": mc.get("snippet", ""),
                "relevance_score": mc.get("relevance_score", 0.0),
                "created_at": mc.get("created_at", ""),
            })
        for ac in ev["attachment_citations"]:
            evidence_summary.append({
                "type": "attachment",
                "id": ac.get("attachment_id", ""),
                "attachment_name": ac.get("attachment_name", ""),
                "pdf_path": ac.get("pdf_path", ""),
                "snippet": ac.get("snippet", ""),
                "relevance_score": ac.get("relevance_score", 0.0),
                "created_at": ac.get("created_at", ""),
            })

        paragraphs.append({
            "paragraph": i + 1,
            "section": event_type,
            "period": period,
            "text": text,
            "participants": ev["involved_participants"][:5],
            "entities": ev["involved_entities"][:5],
            "analyst_notes": notes_by_event.get(event_id, []),
            "citations": citation_ids,
            "evidence": evidence_summary,
            "confidence": ev["confidence"],
        })

    return paragraphs


def _filter_to_case(case_id: str, data: dict) -> dict:
    cases_df = data.get("cases", pd.DataFrame())
    events_df = data.get("events", pd.DataFrame())
    evidence_df = data.get("evidence_links", pd.DataFrame())
    msgs_df = data.get("message_table", pd.DataFrame())
    atts_df = data.get("attachment_table", pd.DataFrame())
    ents_df = data.get("entities", pd.DataFrame())
    notes_df = data.get("analyst_notes", pd.DataFrame())

    case_row = cases_df[cases_df["case_id"].astype(str) == case_id]
    case_info = {} if case_row.empty else case_row.iloc[0].to_dict()

    event_ids: set[str] = set()
    if not evidence_df.empty and "case_id" in evidence_df.columns and "event_id" in evidence_df.columns:
        mask = evidence_df["case_id"].astype(str) == case_id
        event_ids = set(evidence_df.loc[mask, "event_id"].dropna().astype(str))
        event_ids.discard("")
        event_ids.discard("nan")

    if event_ids and "event_id" in events_df.columns:
        case_events = events_df[events_df["event_id"].astype(str).isin(event_ids)].copy()
    elif "case_id" in events_df.columns:
        case_events = events_df[events_df["case_id"].astype(str) == case_id].copy()
    else:
        case_events = events_df.copy()

    event_ids = set(case_events["event_id"].astype(str)) if "event_id" in case_events.columns else set()

    case_evidence = pd.DataFrame()
    if not evidence_df.empty:
        masks: list[pd.Series] = []
        if "event_id" in evidence_df.columns and event_ids:
            masks.append(evidence_df["event_id"].astype(str).isin(event_ids))
        if "case_id" in evidence_df.columns:
            masks.append(evidence_df["case_id"].astype(str) == case_id)
        if masks:
            combined = masks[0]
            for m in masks[1:]:
                combined = combined | m
            case_evidence = evidence_df[combined].copy()

    msg_ids: set[str] = set()
    if not case_evidence.empty and "source_table" in case_evidence.columns:
        mask = case_evidence["source_table"].str.contains("message", case=False, na=False)
        msg_ids = set(case_evidence.loc[mask, "source_id"].astype(str))
    if not msg_ids and not case_evidence.empty and "source_id" in case_evidence.columns:
        msg_ids = set(case_evidence["source_id"].dropna().astype(str))

    if not msgs_df.empty and msg_ids:
        id_col = next((c for c in ["message_id", "email_id"] if c in msgs_df.columns), None)
        case_msgs = msgs_df[msgs_df[id_col].astype(str).isin(msg_ids)].copy() if id_col else msgs_df.iloc[0:0].copy()
    else:
        case_msgs = msgs_df.iloc[0:0].copy()

    att_ids: set[str] = set()
    if not case_evidence.empty and "source_table" in case_evidence.columns:
        mask = case_evidence["source_table"].str.contains("attach", case=False, na=False)
        att_ids.update(case_evidence.loc[mask, "source_id"].astype(str))
    if not case_msgs.empty and "attachment_id" in case_msgs.columns:
        for v in case_msgs["attachment_id"]:
            att_ids.update(_parse_list_field(v))

    if not atts_df.empty and att_ids and "attachment_id" in atts_df.columns:
        case_atts = atts_df[atts_df["attachment_id"].astype(str).isin(att_ids)].copy()
    else:
        case_atts = atts_df.iloc[0:0].copy()

    all_entity_ids: set[str] = set()
    for _, row in case_events.iterrows():
        all_entity_ids.update(_parse_list_field(row.get("involved_entity_ids")))
    if not ents_df.empty and all_entity_ids and "entity_id" in ents_df.columns:
        case_ents = ents_df[ents_df["entity_id"].astype(str).isin(all_entity_ids)].copy()
    else:
        case_ents = ents_df.copy()

    case_notes = notes_df[notes_df["case_id"].astype(str) == case_id].copy() if not notes_df.empty and "case_id" in notes_df.columns else notes_df.copy()

    return {
        "case_info": case_info,
        "events": case_events,
        "evidence_links": case_evidence,
        "messages": case_msgs,
        "attachments": case_atts,
        "entities": case_ents,
        "analyst_notes": case_notes,
    }


def _build_full_timeline_from_extractor(case_id: str, extracted: dict, att_roots: list[str]) -> dict:
    case_info = extracted.get("case_info") or {}
    data = {
        "cases": pd.DataFrame([case_info]) if case_info else pd.DataFrame(),
        "events": extracted.get("events", pd.DataFrame()),
        "evidence_links": extracted.get("evidence_links", pd.DataFrame()),
        "message_table": extracted.get("messages", pd.DataFrame()),
        "attachment_table": extracted.get("attachments", pd.DataFrame()),
        "entities": extracted.get("entities", pd.DataFrame()),
        "analyst_notes": extracted.get("analyst_notes", pd.DataFrame()),
    }
    filtered = _filter_to_case(case_id, data)
    entity_lookup = _build_entity_lookup(filtered["entities"])
    evidence_map = _build_evidence_map(filtered["evidence_links"], filtered["messages"], filtered["attachments"], att_roots)
    tl_events = _build_timeline_events(filtered["events"], evidence_map, entity_lookup)
    narrative = _build_narrative(filtered.get("case_info", {}), tl_events, filtered.get("analyst_notes", pd.DataFrame()))
    total_evidence = sum(e.get("total_evidence_count", 0) for e in tl_events)

    case_info = filtered.get("case_info", {})
    analyst_notes = _build_analyst_notes_list(filtered.get("analyst_notes", pd.DataFrame()))
    evidence_links = _build_evidence_links_list(filtered.get("evidence_links", pd.DataFrame()))
    events = _build_layered_events(tl_events)
    citations_detail = _build_citations_detail(tl_events)

    return {
        "case": _build_case_block(case_info),
        "analyst_notes": analyst_notes,
        "evidence_links": evidence_links,
        "events": events,
        "citations_detail": citations_detail,
        "total_events": len(events),
        "total_evidence": total_evidence,
        "total_analyst_notes": len(analyst_notes),
        "total_entities": sum(len(e.get("entities") or []) for e in events),
        "case_id": _safe_str(case_info.get("case_id", "")),
        "case_name": _safe_str(case_info.get("case_name", "")),
        "description": _safe_str(case_info.get("description", "")),
        "status": _safe_str(case_info.get("status", "")),
        "date_range": {
            "start": _fmt_dt(_parse_timestamp(case_info.get("date_range_start"))),
            "end": _fmt_dt(_parse_timestamp(case_info.get("date_range_end"))),
        },
        "key_persons": _parse_list_field(case_info.get("key_persons")),
        "allegation_keywords": _parse_list_field(case_info.get("allegation_keywords")),
        "timeline_events": tl_events,
        "narrative": narrative,
    }


def format_events_output(result: dict) -> dict:
    out_events = []
    for ev in result.get("timeline_events", []):
        evidence = []
        for mc in ev.get("message_citations", []):
            evidence.append({
                "evidence_id": mc.get("evidence_id", ""),
                "source_type": "message",
                "source_id": mc.get("source_id", ""),
                "from": mc.get("from", ""),
                "to": mc.get("to", ""),
                "cc": mc.get("cc", ""),
                "bcc": mc.get("bcc", ""),
                "email_subject": mc.get("email_subject", ""),
                "body": mc.get("body", ""),
                "date": mc.get("date", ""),
                "thread_id": mc.get("thread_id", ""),
                "snippet": mc.get("snippet", ""),
                "relevance_score": mc.get("relevance_score", 0.0),
                "created_at": mc.get("created_at", ""),
            })
        for ac in ev.get("attachment_citations", []):
            evidence.append({
                "evidence_id": ac.get("evidence_id", ""),
                "source_type": "attachment",
                "attachment_id": ac.get("attachment_id", ""),
                "attachment_name": ac.get("attachment_name", ""),
                "pdf_path": ac.get("pdf_path", ""),
                "email_id": ac.get("email_id", ""),
                "snippet": ac.get("snippet", ""),
                "relevance_score": ac.get("relevance_score", 0.0),
                "created_at": ac.get("created_at", ""),
            })
        out_events.append({
            "event_id": ev["event_id"],
            "event_type": ev["event_type"],
            "timestamp_start": ev.get("timestamp_start"),
            "timestamp_end": ev.get("timestamp_end"),
            "summary": ev["summary"],
            "confidence": ev["confidence"],
            "matched_keywords": ev["matched_keywords"],
            "involved_participants": ev["involved_participants"],
            "involved_entities": ev["involved_entities"],
            "evidence": evidence,
        })
    return {
        "case_id": result["case_id"],
        "generated_at": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_events": result["total_events"],
        "date_range": result["date_range"],
        "timeline_events": out_events,
    }


def format_narrative_output(result: dict) -> dict:
    narrative = result.get("narrative", [])
    return {
        "case_id": result["case_id"],
        "case_name": result["case_name"],
        "total_paragraphs": len(narrative),
        "evidence_count": result["total_evidence"],
        "narrative": narrative,
    }


def _value_is_empty(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, str) and not val.strip():
        return True
    if isinstance(val, (list, dict, set, tuple)) and len(val) == 0:
        return True
    return False


def _drop_key_if_all_empty(records: list[dict], key: str) -> None:
    if not records:
        return
    if all(_value_is_empty(rec.get(key)) for rec in records):
        for rec in records:
            rec.pop(key, None)


def format_timeline_response(data: dict) -> dict:
    """Return API-ready timeline JSON with empty optional fields removed."""
    case = dict(data.get("case") or {})
    notes = [dict(n) for n in data.get("analyst_notes") or []]
    events = [dict(ev) for ev in data.get("events") or []]
    for ev in events:
        ev["entities"] = [dict(ent) for ent in ev.get("entities") or []]

    for key in ("key_persons", "event_progression", "allegation_keywords", "updated_at"):
        if _value_is_empty(case.get(key)):
            case.pop(key, None)

    _drop_key_if_all_empty(notes, "analyst_id")

    all_entities = [ent for ev in events for ent in ev.get("entities") or []]
    _drop_key_if_all_empty(all_entities, "aliases")

    return {
        "case": case,
        "analyst_notes": notes,
        "evidence_links": data.get("evidence_links") or [],
        "events": events,
        "citations_detail": data.get("citations_detail") or [],
        "total_events": data.get("total_events", 0),
        "total_evidence": data.get("total_evidence", 0),
        "total_analyst_notes": data.get("total_analyst_notes", 0),
        "total_entities": data.get("total_entities", 0),
        "generated_at": data.get("generated_at"),
        "elapsed_seconds": data.get("elapsed_seconds"),
    }


def build_timeline_for_case(case_id: str, att_roots: list[str] | None = None) -> dict:
    att_roots = att_roots or []
    extracted = extracting.extract_all_data_for_case(case_id)
    raw = _build_full_timeline_from_extractor(case_id, extracted, att_roots)
    return format_timeline_response(raw)


def build_timeline_raw(case_id: str, att_roots: list[str] | None = None) -> dict:
    """Full internal timeline payload (used by CLI export helpers)."""
    att_roots = att_roots or []
    extracted = extracting.extract_all_data_for_case(case_id)
    return _build_full_timeline_from_extractor(case_id, extracted, att_roots)


def main() -> None:
    parser = argparse.ArgumentParser(description="Timeline reconstruction (DB-backed)")
    parser.add_argument("--case", dest="case_id")
    parser.add_argument("--mode", dest="mode", choices=["events", "narrative", "both"], default="both")
    parser.add_argument("--out", dest="out")
    parser.add_argument("--att-root", dest="att_roots", action="append")
    args = parser.parse_args()

    if not args.case_id:
        try:
            engine = extracting.get_engine()
            cases_df = extracting.get_all_cases(engine)
        except Exception:
            logger.exception("Failed to fetch cases from DB")
            cases_df = None

        print("\n=== Available Cases ===")
        if cases_df is None or cases_df.empty:
            print("  No cases found.")
            return
        try:
            print(cases_df[["case_id", "case_name", "status"]].to_string(index=False))
        except Exception:
            print(cases_df.to_string(index=False))

        choice = input("\nEnter case_id (or Enter for first): ").strip()
        if not choice:
            choice = str(cases_df.iloc[0]["case_id"])
        args.case_id = choice

    result = build_timeline_raw(args.case_id, args.att_roots)

    if args.mode == "events":
        final = format_events_output(result)
    elif args.mode == "narrative":
        final = format_narrative_output(result)
    else:
        final = {"events": format_events_output(result), "narrative": format_narrative_output(result)}

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(final, fh, indent=2, ensure_ascii=False)
        logger.info("Wrote output to %s", args.out)
    else:
        print(json.dumps(final, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
