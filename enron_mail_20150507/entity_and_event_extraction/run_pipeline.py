"""
E-Discovery pipeline — execution order per spec Section 5.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

try:
    from dotenv import load_dotenv

    _ROOT = Path(__file__).resolve().parents[1]
    load_dotenv(_ROOT / ".env")
except ImportError:
    pass

import sys as _sys

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
from nlp.mlflow_tracking import log_metrics, mlflow_run  # noqa: E402

from .clustering import run_clustering
from .data_loaders import (
    by_email_from_participants_df,
    header_entities_for_message
)
from .entity import EntityExtractor, extract_entities_for_message, preprocess_text
from .evidence_and_evidence_link import (
    EventDescriptionService,
    EventExtractor,
    extract_events_for_message,
)
from .analyst_notes import generate_analyst_notes_for_cases
from .pipeline_helpers import (
    CASE_COLUMNS,
    CASE_EVENTS_COLUMNS,
    ENTITY_COLUMNS,
    EVENT_COLUMNS,
    EVIDENCE_CHAIN_COLUMNS,
    EVIDENCE_COLUMNS,
    NOTE_COLUMNS,
    TRIAGE_COLUMNS,
    IdGenerator,
    IncrementalCsvSaver,
    MESSAGE_CSV,
    audit_analyst_notes,
    build_case_events,
    build_evidence_chain,
    choose_body,
    check_effective_body_prerequisite,
    now_utc,
    print_analyst_notes_audit,
    run_flow_validation,
    safe_str,
    validate_pipeline_outputs,
)
from .scoring import score_messages


def process_messages(
    message_df: pd.DataFrame,
    entity_extractor: EntityExtractor,
    event_extractor: EventExtractor,
    event_describer: EventDescriptionService,
    participants_df: pd.DataFrame,
    by_email: dict,
    msg_participants: pd.DataFrame,
    output_dir: Path,
    id_gen: IdGenerator,
    *,
    write_csv: bool = False,
) -> tuple[list[dict], list[dict], dict[str, str], dict[str, list[dict]]]:
    extracted_at = now_utc()
    entity_saver = (
        IncrementalCsvSaver(output_dir / "entities.csv", ENTITY_COLUMNS) if write_csv else None
    )
    event_saver = (
        IncrementalCsvSaver(output_dir / "events.csv", EVENT_COLUMNS) if write_csv else None
    )

    all_entities: list[dict] = []
    all_events: list[dict] = []
    message_text_lookup: dict[str, str] = {}
    entities_by_message: dict[str, list[dict]] = defaultdict(list)

    skipped_tiny = skipped_empty = 0
    total = len(message_df)

    log.info("Entity extraction started for %s messages", total)

    for idx, row in message_df.iterrows():
        if idx > 0 and idx % 500 == 0:
            ent_n = entity_saver.row_count if entity_saver else len(all_entities)
            ev_n = event_saver.row_count if event_saver else len(all_events)
            log.info("Entity extraction progress %s/%s entities=%s events=%s", idx, total, ent_n, ev_n)

        message_id = safe_str(row.get("message_id"))
        thread_id = safe_str(row.get("thread_id"))

        if safe_str(row.get("parse_failure")).lower() in ("true", "1", "yes"):
            continue
        if safe_str(row.get("duplicate_flag")).lower() in ("true", "1", "yes"):
            continue

        input_text, body_used, extraction_note = choose_body(row)
        if not input_text:
            if safe_str(row.get("clean_body")) and len(safe_str(row.get("clean_body"))) <= 30:
                skipped_tiny += 1
            else:
                skipped_empty += 1
            continue

        text = preprocess_text(input_text)
        if not text:
            skipped_empty += 1
            continue

        message_text_lookup[message_id] = text

        entity_rows = extract_entities_for_message(
            text,
            message_id,
            thread_id,
            entity_extractor,
            participants_df,
            {},
            extracted_at,
            id_gen=id_gen,
            body_used=body_used or "effective_body",
            extraction_note=extraction_note,
            by_email=by_email,
        )
        header_rows = header_entities_for_message(
            message_id,
            thread_id,
            msg_participants,
            participants_df,
            by_email,
            id_gen,
            extracted_at,
        )
        if header_rows:
            entity_rows = entity_rows + header_rows

        if entity_rows:
            if entity_saver:
                entity_saver.append(entity_rows)
            all_entities.extend(entity_rows)
            entities_by_message[message_id].extend(entity_rows)

        entity_ids = [e["entity_id"] for e in entity_rows]
        event_rows = extract_events_for_message(
            text,
            row,
            entity_rows,
            entity_ids,
            body_used or "effective_body",
            extracted_at,
            id_gen,
            event_extractor,
            event_describer,
        )
        if event_rows:
            if event_saver:
                event_saver.append(event_rows)
            all_events.extend(event_rows)

    log.info(
        "Entity extraction completed: processed=%s tiny=%s empty=%s entities=%s events=%s",
        total - skipped_tiny - skipped_empty,
        skipped_tiny,
        skipped_empty,
        len(all_entities),
        len(all_events),
    )
    return all_entities, all_events, message_text_lookup, dict(entities_by_message)


def backfill_events(events: list[dict], assignments: dict[str, dict]) -> None:
    for ev in events:
        eid = ev.get("event_id", "")
        info = assignments.get(eid, {})
        ev["event_chain_id"] = info.get("event_chain_id") or ""
        pos = info.get("chain_position")
        ev["chain_position"] = pos if pos is not None and pos != "" else ""


def run_pipeline(
    sample_rows: int | None = None,
    output_dir: Path | None = None,
    *,
    message_df: pd.DataFrame | None = None,
    participants_df: pd.DataFrame | None = None,
    message_participants_df: pd.DataFrame | None = None,
    generate_notes: bool = True,
    use_groq_events: bool = True,
    persist_db: bool = False,
    skip_entities_db: bool = False,
    full_entities_db: bool = False,
    write_csv: bool = False,
) -> Path:
    output_dir = output_dir or (Path(__file__).resolve().parents[1] / "data")
    repo_root = Path(__file__).resolve().parents[1]
    id_gen = IdGenerator()

    log.info("Entity pipeline: loading messages")
    if message_df is None:
        from database import get_connection

        from .data_loaders import load_messages_from_db

        conn = get_connection()
        try:
            message_df = load_messages_from_db(conn, limit=sample_rows)
        finally:
            conn.close()
    elif sample_rows is not None:
        message_df = message_df.head(sample_rows)
    check_effective_body_prerequisite(message_df)
    msg_ids = set(message_df["message_id"].astype(str))
    log.info("Loaded %s messages for entity extraction", len(message_df))

    if participants_df is not None:
        by_email = by_email_from_participants_df(participants_df)
        msg_participants = (
            message_participants_df
            if message_participants_df is not None
            else pd.DataFrame(columns=["message_id", "participant_id", "role"])
        )
        log.info(
            "Using in-memory participants=%s message_participants=%s",
            len(participants_df),
            len(msg_participants),
        )
    else:
        log.info("Loading participants from database")
        from database import get_connection
        from .data_loaders import load_message_participants_from_db, load_participants_from_db

        conn = get_connection()
        try:
            participants_df, by_email = load_participants_from_db(conn)
            msg_participants = load_message_participants_from_db(conn, msg_ids)
        finally:
            conn.close()

    log.info("NLP extraction (entities + events) started")
    entity_extractor = EntityExtractor()
    event_extractor = EventExtractor()
    event_describer = EventDescriptionService(use_groq=use_groq_events)

    entities, events, msg_lookup, entities_by_message = process_messages(
        message_df,
        entity_extractor,
        event_extractor,
        event_describer,
        participants_df,
        by_email,
        msg_participants,
        output_dir,
        id_gen,
        write_csv=write_csv,
    )

    events_by_message: dict[str, list[dict]] = defaultdict(list)
    for ev in events:
        events_by_message[ev.get("source_message_id", "")].append(ev)

    log.info("Event detection and clustering started")
    cases, event_assignments = run_clustering(events, message_df, id_gen, by_email=by_email)
    cases_df = pd.DataFrame(cases)
    if cases_df.empty:
        cases_df = pd.DataFrame(columns=CASE_COLUMNS)
    else:
        cases_df = cases_df[CASE_COLUMNS]
    if write_csv:
        cases_df.to_csv(output_dir / "cases.csv", index=False)
    log.info("Clustering completed: %s cases", len(cases))

    log.info("Scoring and evidence linking started")
    evidence_links, triage_queue = score_messages(
        message_df,
        cases,
        dict(events_by_message),
        entities_by_message,
        msg_participants,
        participants_df,
        msg_lookup,
        id_gen,
        event_assignments=event_assignments,
        by_email=by_email,
    )
    triage_df = pd.DataFrame(triage_queue)
    if triage_df.empty:
        triage_df = pd.DataFrame(columns=TRIAGE_COLUMNS)
    else:
        triage_df = triage_df[TRIAGE_COLUMNS]
    if write_csv:
        triage_df.to_csv(output_dir / "triage_queue.csv", index=False)

    ev_df = pd.DataFrame(evidence_links)
    if ev_df.empty:
        ev_df = pd.DataFrame(columns=EVIDENCE_COLUMNS)
    else:
        ev_df = ev_df[EVIDENCE_COLUMNS]
    if write_csv:
        ev_df.to_csv(output_dir / "evidence_links.csv", index=False)

    log.info("Back-filling event chain metadata")
    backfill_events(events, event_assignments)
    if write_csv:
        pd.DataFrame(events)[EVENT_COLUMNS].to_csv(output_dir / "events.csv", index=False)

    log.info("Building case_events and evidence_chain mappings")
    case_events_rows = build_case_events(events)
    ce_df = pd.DataFrame(case_events_rows)
    if ce_df.empty:
        ce_df = pd.DataFrame(columns=CASE_EVENTS_COLUMNS)
    else:
        ce_df = ce_df[CASE_EVENTS_COLUMNS]
    if write_csv:
        ce_df.to_csv(output_dir / "case_events.csv", index=False)

    evidence_chain_rows = build_evidence_chain(cases, events, message_df)
    ec_df = pd.DataFrame(evidence_chain_rows)
    if ec_df.empty:
        ec_df = pd.DataFrame(columns=EVIDENCE_CHAIN_COLUMNS)
    else:
        ec_df = ec_df[EVIDENCE_CHAIN_COLUMNS]
    if write_csv:
        ec_df.to_csv(output_dir / "evidence_chain.csv", index=False)
    log.info(
        "Mapping tables built: case_events=%s evidence_chain=%s",
        len(case_events_rows),
        len(evidence_chain_rows),
    )

    notes: list[dict] = []
    if generate_notes and cases:
        log.info("Analyst notes generation started")
        entities_dict = {e["entity_id"]: e for e in entities}
        notes = generate_analyst_notes_for_cases(
            cases,
            evidence_links,
            events,
            entities_dict,
            message_df,
            id_gen,
        )
        if write_csv:
            pd.DataFrame(notes)[NOTE_COLUMNS].to_csv(
                output_dir / "analyst_notes.csv", index=False
            )
        print_analyst_notes_audit(audit_analyst_notes(notes))
    elif write_csv:
        pd.DataFrame(columns=NOTE_COLUMNS).to_csv(
            output_dir / "analyst_notes.csv", index=False
        )

    chained = sum(1 for e in events if safe_str(e.get("event_chain_id")))
    log.info(
        "Entity pipeline summary: cases=%s entities=%s events=%s evidence_links=%s "
        "triage_queue=%s notes=%s chained_events=%s/%s",
        len(cases),
        len(entities),
        len(events),
        len(evidence_links),
        len(triage_queue),
        len(notes),
        chained,
        len(events),
    )

    validate_pipeline_outputs(
        message_df, entities, events, cases, evidence_links, notes, msg_lookup
    )
    run_flow_validation(
        cases,
        evidence_links,
        events,
        entities,
        notes,
        message_df,
        msg_participants,
        participants_df,
        output_path=output_dir / "test_flow_output.json",
    )

    if persist_db:
        log.info("PostgreSQL persistence started")
        from .persist_postgres import persist_entity_outputs

        if not write_csv:
            log.info("Writing staging files for DB loader only (not used between modules)")
            pd.DataFrame(entities)[ENTITY_COLUMNS].to_csv(output_dir / "entities.csv", index=False)
            pd.DataFrame(events)[EVENT_COLUMNS].to_csv(output_dir / "events.csv", index=False)
            cases_df.to_csv(output_dir / "cases.csv", index=False)
            ev_df.to_csv(output_dir / "evidence_links.csv", index=False)
            ce_df.to_csv(output_dir / "case_events.csv", index=False)
            ec_df.to_csv(output_dir / "evidence_chain.csv", index=False)
        counts = persist_entity_outputs(
            output_dir,
            skip_entities=skip_entities_db,
            full_entities=full_entities_db,
        )
        log.info("PostgreSQL persistence completed: %s", counts)

    with mlflow_run("entity_event_extraction", "extraction"):
        log_metrics({
            "messages": len(message_df),
            "entities": len(entities),
            "events": len(events),
            "cases": len(cases),
            "evidence_links": len(evidence_links),
            "triage_queue": len(triage_queue),
            "analyst_notes": len(notes),
        })

    return output_dir
