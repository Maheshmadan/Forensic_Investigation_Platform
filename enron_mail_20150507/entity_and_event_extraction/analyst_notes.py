
import json
import re
import time
from pathlib import Path
import pandas as pd

from .groq_client import GroqClient
from .pipeline_helpers import IdGenerator, now_utc, safe_str

log = __import__("logging").getLogger("ediscovery.analyst_notes")


def measure_groq_latency(client, model_name, n_trials=3):
    trial_prompt = (
        "You are an analyst. Respond with exactly one sentence summarising "
        "a fictional invoice dispute. No more than 20 words."
    )
    latencies = []
    print(f"[RATE LIMIT CALIBRATION] Sending {n_trials} trial requests...")
    for i in range(n_trials):
        t_start = time.time()
        try:
            if client.client:
                response = client.client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": trial_prompt}],
                    max_tokens=40,
                    temperature=0.0,
                )
                elapsed = time.time() - t_start
                latencies.append(elapsed)
                print(f"  Trial {i+1}: {elapsed:.2f}s")
        except Exception as exc:
            latencies.append(time.time() - t_start)
            print(f"  Trial {i+1}: FAILED — {exc}")
        if i < n_trials - 1:
            time.sleep(2)
    if latencies:
        max_lat = max(latencies)
    else:
        max_lat = 3.0
    sleep_interval = max(3.0, round(max_lat * 1.5, 1))
    print(f"[RATE LIMIT CALIBRATION] sleep_interval={sleep_interval}s")
    return sleep_interval, latencies


def write_groq_calibration(sleep_interval, trial_latencies, status="ok"):
    cal_path = Path(__file__).resolve().parent / "outputs" / "groq_calibration.json"
    cal_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cal_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "trial_latencies_seconds": trial_latencies,
                "sleep_interval_used_seconds": sleep_interval,
                "status": status,
            },
            f,
            indent=2,
        )


def build_analyst_note_prompt(
    case,
    evidence_links,
    events_by_id,
    entities_by_id,
    messages_df,
    events_by_message=None,
):
    case_id = case.get("case_id", "")
    elinks = []
    for el in evidence_links:
        if el.get("case_id") == case_id:
            elinks.append(el)
    msg_ids = []
    seen_msg = set()
    for el in elinks:
        mid = el.get("message_id")
        if mid and mid not in seen_msg:
            seen_msg.add(mid)
            msg_ids.append(mid)

    threads = {}
    for mid in msg_ids:
        m = messages_df[messages_df["message_id"].astype(str) == str(mid)]
        if m.empty:
            continue
        row = m.iloc[0]
        tid = safe_str(row.get("thread_id"))
        if tid not in threads:
            threads[tid] = []
        threads[tid].append(mid)

    blocks = []
    for tid, mids in threads.items():
        blocks.append(f"--- Thread {tid} ---")
        for mid in sorted(mids):
            m = messages_df[messages_df["message_id"].astype(str) == str(mid)].iloc[0]
            body = safe_str(m.get("effective_body"))[:300]
            blocks.append(
                f"[{mid}] {safe_str(m.get('date_utc'))} | FROM: {safe_str(m.get('from_email'))} "
                f"-> TO: {safe_str(m.get('to_email'))}\n"
                f"Subject: {safe_str(m.get('subject'))}\nBody: {body}"
            )
            for el in elinks:
                if el.get("message_id") != mid:
                    continue
                eid = safe_str(el.get("event_id"))
                if eid and eid in events_by_id:
                    ev = events_by_id[eid]
                    blocks.append(
                        f"Event: [{ev.get('event_type')}] {ev.get('event_description', '')}"
                    )
                    for ent_id in _parse_entity_ids(ev.get("involved_entity_ids")):
                        ent = entities_by_id.get(ent_id)
                        if ent:
                            blocks.append(
                                f"  Entity: {ent.get('normalized_value')} ({ent.get('entity_type')})"
                            )
            if events_by_message:
                seen_events = set()
                for el in elinks:
                    if el.get("message_id") == mid and safe_str(el.get("event_id")):
                        seen_events.add(safe_str(el.get("event_id")))
                for ev in events_by_message.get(str(mid), []):
                    eid = safe_str(ev.get("event_id"))
                    if not eid or eid in seen_events:
                        continue
                    blocks.append(
                        f"Event: [{ev.get('event_type')}] {ev.get('event_description', '')}"
                    )
                    for ent_id in _parse_entity_ids(ev.get("involved_entity_ids")):
                        ent = entities_by_id.get(ent_id)
                        if ent:
                            blocks.append(
                                f"  Entity: {ent.get('normalized_value')} ({ent.get('entity_type')})"
                            )

    evidence_text = "\n".join(blocks)
    return (
        "You are a forensic investigative analyst. Write a professional analyst note "
        "grounded ONLY in the evidence below. Third person. 4-6 sentences.\n\n"
        f"=== CASE ===\n"
        f"Case ID: {case_id}\n"
        f"Category: {case.get('case_category')}\n"
        f"Chain Name: {case.get('case_name')}\n"
        f"Keywords: {case.get('allegation_keywords')}\n"
        f"Date range: {case.get('date_range_start')} to {case.get('date_range_end')}\n"
        f"Chain period: {case.get('date_start')} to {case.get('date_end')}\n"
        f"Cluster score: {case.get('cluster_score')} | Dialogue: {case.get('dialogue_ratio')}\n\n"
        f"=== EVIDENCE ===\n{evidence_text}\n\n"
        "End with note_type and note_text on separate lines:\n"
        "note_type: Interpretation|Anomaly|Contradiction|Corroboration|Flag for Review\n"
        "note_text: ..."
    )


VALID_NOTE_TYPES = (
    "Interpretation",
    "Anomaly",
    "Contradiction",
    "Corroboration",
    "Flag for Review",
)


def parse_note_response(raw):
    note_type = "Interpretation"
    note_text = raw.strip()
    m_type = re.search(r"note_type\s*:\s*([^\n\r]+)", raw, re.I)
    m_text = re.search(r"note_text\s*:\s*(.+)", raw, re.S | re.I)
    if m_type:
        candidate = m_type.group(1).strip().strip(".")
        matched = None
        for t in VALID_NOTE_TYPES:
            if t.lower() in candidate.lower():
                matched = t
                break
        if matched:
            note_type = matched
        elif candidate:
            note_type = candidate.split()[0]
        else:
            note_type = "Interpretation"
    if m_text:
        note_text = m_text.group(1).strip()
    elif "note_type" in raw.lower():
        note_text = re.sub(r"note_type\s*:.*", "", raw, flags=re.I).strip()
    note_text = re.sub(r"\s*note_text\s*$", "", note_text, flags=re.I).strip()
    return note_type, note_text


def _ensure_msg_citation(note_text, case_msg_ids):
    text = (note_text or "").strip()
    if "[MSG" in text:
        return text
    bare = re.search(r"\b(MSG\d{3,6})\b", text)
    if bare:
        token = bare.group(1)
        return text.replace(token, f"[{token}]", 1)
    cite = ""
    for m in case_msg_ids:
        if m:
            cite = m
            break
    if cite:
        if text and not text.endswith((".", " ")):
            sep = " "
        else:
            sep = ""
        return f"{text}{sep}[{cite}]".strip()
    return text


def generate_analyst_notes_for_cases(
    cases,
    evidence_links,
    events,
    entities_by_id,
    messages_df,
    id_gen,
):
    groq = GroqClient()
    events_by_id = {}
    for e in events:
        events_by_id[e["event_id"]] = e
    events_by_message = {}
    for ev in events:
        mid = safe_str(ev.get("source_message_id"))
        if mid not in events_by_message:
            events_by_message[mid] = []
        events_by_message[mid].append(ev)
    notes = []
    failed = []

    sleep_interval = 3.0
    trial_latencies = []
    cal_status = "unavailable"
    if groq.available:
        try:
            sleep_interval, trial_latencies = measure_groq_latency(groq, groq.model)
            cal_status = "ok"
        except Exception as exc:
            print(f"[RATE LIMIT CALIBRATION] FAILED — {exc}")
            cal_status = f"failed: {exc}"
    write_groq_calibration(sleep_interval, trial_latencies, cal_status)

    for i, case in enumerate(cases):
        cid = case.get("case_id", "")
        print(f"[ANALYST NOTES] {cid} ({i+1}/{len(cases)})")
        prompt = build_analyst_note_prompt(
            case,
            evidence_links,
            events_by_id,
            entities_by_id,
            messages_df,
            events_by_message=events_by_message,
        )
        note_type, note_text = "Interpretation", ""
        try:
            if groq.available:
                text = None
                for attempt in range(1, 4):
                    try:
                        text = groq.chat(prompt, max_tokens=400, temperature=0.2)
                        break
                    except Exception as exc:
                        if "429" in str(exc) and attempt < 3:
                            wait = sleep_interval * 3
                            print(f"  429 — wait {wait}s")
                            time.sleep(wait)
                        else:
                            raise
                if text:
                    note_type, note_text = parse_note_response(text)
            if not note_text:
                elink_ids = []
                for el in evidence_links:
                    if el.get("case_id") == cid and safe_str(el.get("message_id")):
                        elink_ids.append(safe_str(el.get("message_id")))
                if elink_ids:
                    cite = elink_ids[0]
                else:
                    cite = "MSG0000"
                note_text = (
                    f"Case {cid} ({case.get('case_category')}) contains "
                    f"{case.get('event_count', 0)} events across "
                    f"{case.get('message_count', 0)} messages. "
                    f"Review evidence starting at [{cite}]. Manual review recommended."
                )
        except Exception as exc:
            failed.append({"case_id": cid, "error": str(exc)})
            note_text = f"Automated note generation failed for {cid}: {exc}"

        case_msg_ids = []
        for el in evidence_links:
            if el.get("case_id") == cid and safe_str(el.get("message_id")):
                case_msg_ids.append(safe_str(el.get("message_id")))
        note_text = _ensure_msg_citation(note_text, case_msg_ids)

        if groq.available and note_text and not note_text.lower().startswith("automated note generation failed"):
            groq_model_used = getattr(groq, "active_model", groq.model)
        else:
            groq_model_used = "template"

        notes.append(
            {
                "note_id": id_gen.next_note(),
                "case_id": cid,
                "event_id": "",
                "entity_id": "",
                "note_text": note_text,
                "note_type": note_type,
                "created_by": "system",
                "created_at": now_utc(),
                "is_privileged": False,
                "groq_model_used": groq_model_used,
            }
        )

        event_notes = _build_event_level_notes(
            cid, case, events, events_by_id, entities_by_id, id_gen, groq
        )
        notes.extend(event_notes)
        time.sleep(sleep_interval)

    if failed:
        print(f"[ANALYST NOTES] Failed: {len(failed)} cases")
    return notes


def _build_event_level_notes(
    case_id,
    case,
    events,
    events_by_id,
    entities_by_id,
    id_gen,
    groq,
):
    """One factual note per chain event, with event_id and a key entity_id filled."""
    chain_events = []
    for ev in events:
        if safe_str(ev.get("event_chain_id")) == case_id:
            chain_events.append(ev)
    chain_events.sort(key=lambda e: safe_str(e.get("chain_position")) or "0")
    notes = []
    for ev in chain_events:
        eid = safe_str(ev.get("event_id"))
        if not eid:
            continue
        ent_ids = _parse_entity_ids(ev.get("involved_entity_ids"))
        key_entity_id = ""
        for cand in ent_ids:
            ent = entities_by_id.get(cand)
            if ent and (
                ent.get("entity_type") == "Money"
                or (ent.get("entity_type") == "Person" and ent.get("participant_id"))
            ):
                key_entity_id = cand
                break
        if not key_entity_id and ent_ids:
            key_entity_id = ent_ids[0]

        mid = safe_str(ev.get("source_message_id"))
        etype = safe_str(ev.get("event_type"))
        desc = safe_str(ev.get("event_description"))
        if desc:
            note_text = f"{etype} event in chain {case_id}: {desc[:200]}"
        else:
            note_text = f"{etype} event recorded for {case_id}."
        if mid and f"[{mid}]" not in note_text:
            note_text = f"{note_text} [{mid}]"

        notes.append(
            {
                "note_id": id_gen.next_note(),
                "case_id": case_id,
                "event_id": eid,
                "entity_id": key_entity_id,
                "note_text": note_text,
                "note_type": "Interpretation",
                "created_by": "system",
                "created_at": now_utc(),
                "is_privileged": False,
                "groq_model_used": "template-event",
            }
        )
    return notes


def _parse_entity_ids(value):
    if isinstance(value, list):
        return value
    if isinstance(value, str) and value.strip():
        try:
            p = json.loads(value)
            if isinstance(p, list):
                return p
            return []
        except json.JSONDecodeError:
            return []
    return []
