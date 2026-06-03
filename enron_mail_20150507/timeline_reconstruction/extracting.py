import json
import sys
from pathlib import Path

import pandas as pd
from sqlalchemy import text
import logging

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from database import get_engine as _shared_engine  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


def get_engine():
    try:
        engine = _shared_engine()
        logger.info("Database connection successful.")
        return engine
    except Exception as e:
        logger.error(f"Could not connect to database: {e}")
        raise



def get_all_cases(engine):
    """
    Returns a list of all cases from the database.
    Each item has: case_id, case_name, description, status, date range.
    """
    query = """
        SELECT
            case_id,
            case_name,
            description,
            status,
            date_range_start,
            date_range_end,
            created_at
        FROM cases
        ORDER BY created_at DESC
    """
    try:
        df = pd.read_sql(query, engine)
        logger.info(f"Found {len(df)} cases in the database.")
        return df
    except Exception as e:
        logger.error(f"Error fetching cases: {e}")
        return pd.DataFrame()



def get_events_for_case(engine, case_id):
    """
    Returns all events linked to this case, sorted by timestamp.
    Events are the backbone of the timeline.
    """
    query = """
        SELECT
            event_id,
            event_type,
            timestamp,
            timestamp_start,
            timestamp_end,
            involved_participants,
            involved_entity_ids,
            summary,
            confidence,
            matched_keywords,
            supporting_evidence_ids,
            source_table,
            source_id,
            related_entity_ids,
            case_id
        FROM events
        WHERE case_id = :case_id
        ORDER BY
            COALESCE(timestamp, timestamp_start) ASC NULLS LAST
    """
    try:
        df = pd.read_sql(text(query), engine, params={"case_id": case_id})
        logger.info(f"Found {len(df)} events for case {case_id}.")
        return df
    except Exception as e:
        logger.error(f"Error fetching events for case {case_id}: {e}")
        return pd.DataFrame()



def get_evidence_for_case(engine, case_id):
    """
    Returns all evidence links for this case.
    Each evidence link ties an event to a source message or attachment.
    """
    query = """
        SELECT
            evidence_id,
            case_id,
            event_id,
            source_table,
            source_id,
            snippet,
            relevance_score,
            created_at
        FROM evidence_links
        WHERE case_id = :case_id
        ORDER BY relevance_score DESC NULLS LAST
    """
    try:
        df = pd.read_sql(text(query), engine, params={"case_id": case_id})
        logger.info(f"Found {len(df)} evidence links for case {case_id}.")
        return df
    except Exception as e:
        logger.error(f"Error fetching evidence for case {case_id}: {e}")
        return pd.DataFrame()



def _message_table_columns(engine) -> set[str]:
    q = text(
        """
        SELECT column_name FROM information_schema.columns
        WHERE table_schema = 'public' AND table_name = 'message_table'
        """
    )
    return set(pd.read_sql(q, engine)["column_name"].tolist())


def _message_table_has_legacy_schema(engine) -> bool:
    """Docker/wide schema uses sender/email_to; not normalization-aligned."""
    cols = _message_table_columns(engine)
    return "sender" in cols and "email_sender" not in cols and "from_email" not in cols


def _message_table_has_canonical_schema(engine) -> bool:
    from schema.message_table import has_canonical_schema

    return has_canonical_schema(_message_table_columns(engine))


def get_messages_for_case(engine, message_ids):
    """
    Given a list of message source_ids, pull the relevant message details.
    Prefers message_table; falls back to messages when message_table is empty.
    """
    if not message_ids:
        return pd.DataFrame()

    placeholders_a = ", ".join([f":id_{i}" for i in range(len(message_ids))])
    placeholders_b = ", ".join([f":eid_{i}" for i in range(len(message_ids))])
    params = {f"id_{i}": mid for i, mid in enumerate(message_ids)}
    params.update({f"eid_{i}": mid for i, mid in enumerate(message_ids)})

    try:
        cnt = pd.read_sql(text("SELECT COUNT(*) AS n FROM message_table"), engine).iloc[0]["n"]
        if int(cnt) > 0:
            if _message_table_has_canonical_schema(engine):
                from schema.message_table import MESSAGE_TABLE_SELECT_ALIASED

                query = f"""
                    SELECT {MESSAGE_TABLE_SELECT_ALIASED}
                    FROM message_table
                    WHERE message_id IN ({placeholders_a})
                       OR source_message_id IN ({placeholders_b})
                """
            elif _message_table_has_legacy_schema(engine):
                query = f"""
                    SELECT
                        message_id,
                        email_id,
                        sender AS email_sender,
                        email_to,
                        email_subject,
                        COALESCE(date, email_date::timestamptz) AS email_date,
                        body,
                        thread_key AS thread_id,
                        sender_name,
                        receiver_name,
                        mailbox_owner AS folder,
                        mailbox_owner
                    FROM message_table
                    WHERE message_id IN ({placeholders_a})
                       OR email_id IN ({placeholders_b})
                """
            else:
                query = f"""
                    SELECT
                        message_id,
                        email_id,
                        email_sender,
                        email_to,
                        email_subject,
                        email_date,
                        body,
                        thread_id,
                        sender_name,
                        receiver_name,
                        folder,
                        mailbox_owner
                    FROM message_table
                    WHERE message_id IN ({placeholders_a})
                       OR email_id IN ({placeholders_b})
                """
            df = pd.read_sql(text(query), engine, params=params)
            if not df.empty:
                logger.info("Fetched %d messages from message_table.", len(df))
                return df

        query_msgs = f"""
            SELECT
                source_message_id AS message_id,
                source_message_id AS email_id,
                NULL AS email_sender,
                NULL AS email_to,
                subject AS email_subject,
                date_utc AS email_date,
                COALESCE(effective_body, clean_body) AS body,
                thread_id::text AS thread_id,
                NULL AS sender_name,
                NULL AS receiver_name,
                NULL AS folder,
                NULL AS mailbox_owner
            FROM messages
            WHERE source_message_id IN ({placeholders_a})
               OR source_message_id IN ({placeholders_b})
        """
        df = pd.read_sql(text(query_msgs), engine, params=params)
        logger.info("Fetched %d messages (messages table fallback).", len(df))
        return df
    except Exception as e:
        logger.error(f"Error fetching messages: {e}")
        return pd.DataFrame()



def get_attachments_for_case(engine, attachment_ids):
    """
    Given a list of attachment source_ids, pull the relevant attachment details.
    """
    if not attachment_ids:
        return pd.DataFrame()

    placeholders = ", ".join([f":id_{i}" for i in range(len(attachment_ids))])
    params = {f"id_{i}": aid for i, aid in enumerate(attachment_ids)}

    query = f"""
        SELECT
            attachment_id,
            email_id,
            attachment_name,
            attachment_type,
            sender,
            receiver,
            timestamp,
            email_subject,
            short_attachment_description,
            confidence_score,
            attachment_label,
            text_content,
            subject
        FROM attachment_table
        WHERE attachment_id IN ({placeholders})
    """
    try:
        df = pd.read_sql(text(query), engine, params=params)
        logger.info(f"Fetched {len(df)} attachments for timeline.")
        return df
    except Exception as e:
        logger.error(f"Error fetching attachments: {e}")
        return pd.DataFrame()



def _parse_entity_id_list(val) -> list[str]:
    """Parse involved_entity_ids from DB (JSON array, Postgres array, or CSV)."""
    if val is None:
        return []
    try:
        if pd.isna(val):
            return []
    except Exception:
        pass
    if isinstance(val, list):
        return [str(v).strip().strip("\"'") for v in val if str(v).strip()]
    text_val = str(val).strip()
    if not text_val:
        return []
    try:
        parsed = json.loads(text_val)
        if isinstance(parsed, list):
            return [str(v).strip().strip("\"'") for v in parsed if str(v).strip()]
    except Exception:
        pass
    if (text_val.startswith("{") and text_val.endswith("}")) or (
        text_val.startswith("[") and text_val.endswith("]")
    ):
        inner = text_val[1:-1]
        return [x.strip().strip("\"'") for x in inner.split(",") if x.strip()]
    return [x.strip().strip("\"'") for x in text_val.split(",") if x.strip()]


def get_entities_for_case(engine, entity_ids):
    """
    Pull entity details for entities involved in case events.
    """
    if not entity_ids:
        return pd.DataFrame()

    placeholders = ", ".join([f":id_{i}" for i in range(len(entity_ids))])
    params = {f"id_{i}": eid for i, eid in enumerate(entity_ids)}

    query = f"""
        SELECT
            entity_id,
            entity_type,
            canonical_name,
            aliases,
            mention_count,
            confidence
        FROM entities
        WHERE entity_id IN ({placeholders})
    """
    try:
        df = pd.read_sql(text(query), engine, params=params)
        logger.info(f"Fetched {len(df)} entities for timeline.")
        return df
    except Exception as e:
        logger.error(f"Error fetching entities: {e}")
        return pd.DataFrame()



def get_analyst_notes_for_case(engine, case_id):
    """
    Pull analyst notes for the case - useful for narrative mode.
    Notes are stored per chapter so we can generate a structured narrative.
    """
    query = """
        SELECT
            note_id,
            case_id,
            analyst_id,
            chapter_num,
            chapter_label,
            note_text,
            linked_event_id,
            linked_evidence_id,
            created_at
        FROM analyst_notes
        WHERE case_id = :case_id
        ORDER BY chapter_num ASC NULLS LAST, created_at ASC
    """
    try:
        df = pd.read_sql(text(query), engine, params={"case_id": case_id})
        logger.info(f"Found {len(df)} analyst notes for case {case_id}.")
        return df
    except Exception as e:
        logger.error(f"Error fetching analyst notes for case {case_id}: {e}")
        return pd.DataFrame()



def get_case_by_id(engine, case_id):
    """
    Get a single case record by case_id.
    Returns a dict or None if not found.
    """
    query = """
        SELECT
            case_id,
            case_name,
            description,
            status,
            event_progression,
            allegation_keywords,
            key_persons,
            date_range_start,
            date_range_end,
            created_at,
            updated_at
        FROM cases
        WHERE case_id = :case_id
        LIMIT 1
    """
    try:
        df = pd.read_sql(text(query), engine, params={"case_id": case_id})
        if df.empty:
            logger.warning(f"No case found with id={case_id}")
            return None
        return df.iloc[0].to_dict()
    except Exception as e:
        logger.error(f"Error fetching case {case_id}: {e}")
        return None



def extract_all_data_for_case(case_id):
    """
    Main function. Given a case_id, extracts ALL data needed to build the timeline.

    Returns a dict with:
      - case_info       : dict with case metadata
      - events          : DataFrame of events
      - evidence_links  : DataFrame of evidence links
      - messages        : DataFrame of relevant messages
      - attachments     : DataFrame of relevant attachments
      - entities        : DataFrame of relevant entities
      - analyst_notes   : DataFrame of analyst notes
    """
    engine = get_engine()

    logger.info(f"Extracting data for case_id={case_id}")
    case_info = get_case_by_id(engine, case_id)
    if case_info is None:
        raise ValueError(f"Case with id={case_id} not found in database.")

    events_df = get_events_for_case(engine, case_id)

    evidence_df = get_evidence_for_case(engine, case_id)

    message_ids = []
    attachment_ids = []

    if not evidence_df.empty:
        msg_evidence = evidence_df[evidence_df["source_table"] == "message_table"]
        att_evidence = evidence_df[evidence_df["source_table"] == "attachment_table"]

        message_ids = msg_evidence["source_id"].dropna().unique().tolist()
        attachment_ids = att_evidence["source_id"].dropna().unique().tolist()

    messages_df = get_messages_for_case(engine, message_ids)
    attachments_df = get_attachments_for_case(engine, attachment_ids)

    all_entity_ids: list[str] = []
    if not events_df.empty and "involved_entity_ids" in events_df.columns:
        for val in events_df["involved_entity_ids"].dropna():
            all_entity_ids.extend(_parse_entity_id_list(val))
    all_entity_ids = list(dict.fromkeys(all_entity_ids))

    entities_df = get_entities_for_case(engine, all_entity_ids)
    if entities_df.empty and all_entity_ids:
        logger.warning(
            "No entities in PostgreSQL for %d ids — load data/entities.csv via "
            "entity load tooling or persist_postgres after extraction",
            len(all_entity_ids),
        )

    notes_df = get_analyst_notes_for_case(engine, case_id)

    logger.info("Extraction complete.")

    return {
        "case_info":      case_info,
        "events":         events_df,
        "evidence_links": evidence_df,
        "messages":       messages_df,
        "attachments":    attachments_df,
        "entities":       entities_df,
        "analyst_notes":  notes_df,
    }



if __name__ == "__main__":
    engine = get_engine()
    cases = get_all_cases(engine)
    print("\n=== Available Cases ===")
    print(cases[["case_id", "case_name", "status"]].to_string(index=False))