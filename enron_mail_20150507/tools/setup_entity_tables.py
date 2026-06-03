
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from database import get_connection
from schema.message_table import MESSAGE_TABLE_DDL

SQL = """
CREATE TABLE IF NOT EXISTS entities (
    entity_id TEXT PRIMARY KEY,
    entity_type TEXT,
    canonical_name TEXT,
    raw_value TEXT,
    normalized_value TEXT,
    aliases TEXT,
    source_id TEXT,
    thread_id TEXT,
    mention_count INTEGER DEFAULT 1,
    confidence DOUBLE PRECISION,
    char_start INTEGER,
    char_end INTEGER,
    participant_id TEXT,
    is_resolved BOOLEAN DEFAULT FALSE,
    money_numeric DOUBLE PRECISION,
    extracted_at TIMESTAMP
);

CREATE TABLE IF NOT EXISTS cases (
    case_id TEXT PRIMARY KEY,
    case_name TEXT NOT NULL,
    case_category TEXT,
    description TEXT,
    status TEXT,
    allegation_keywords TEXT,
    key_persons TEXT,
    incident_date DATE,
    date_range_start TIMESTAMP,
    date_range_end TIMESTAMP,
    priority TEXT,
    created_by TEXT,
    created_at TIMESTAMP,
    updated_at TIMESTAMP,
    event_progression TEXT
);

CREATE TABLE IF NOT EXISTS events (
    event_id TEXT PRIMARY KEY,
    case_id TEXT,
    event_type TEXT,
    timestamp TIMESTAMP,
    timestamp_start TIMESTAMP,
    timestamp_end TIMESTAMP,
    summary TEXT,
    confidence DOUBLE PRECISION,
    matched_keywords TEXT,
    involved_participants TEXT,
    involved_entity_ids TEXT,
    supporting_evidence_ids TEXT,
    source_table TEXT,
    source_id TEXT,
    related_entity_ids TEXT,
    extracted_at TIMESTAMP
);

CREATE TABLE IF NOT EXISTS evidence_links (
    evidence_id TEXT PRIMARY KEY,
    case_id TEXT,
    event_id TEXT,
    source_table TEXT,
    source_id TEXT,
    snippet TEXT,
    relevance_score DOUBLE PRECISION,
    entity_id TEXT,
    thread_id TEXT,
    attachment_id TEXT,
    relevance_reason TEXT,
    added_by TEXT,
    created_at TIMESTAMP
);

CREATE TABLE IF NOT EXISTS analyst_notes (
    note_id TEXT PRIMARY KEY,
    case_id TEXT,
    analyst_id TEXT,
    chapter_num INTEGER,
    chapter_label TEXT,
    note_text TEXT,
    linked_event_id TEXT,
    linked_evidence_id TEXT,
    note_type TEXT,
    created_by TEXT,
    created_at TIMESTAMP,
    is_privileged BOOLEAN DEFAULT FALSE
);

CREATE TABLE IF NOT EXISTS triage (
    message_id TEXT PRIMARY KEY,
    thread_id TEXT NOT NULL,
    source_message_id TEXT,
    message_id_int INTEGER,
    thread_id_int INTEGER,
    effective_body TEXT,
    effective_body_source TEXT,
    triage_label TEXT,
    priority_score DOUBLE PRECISION,
    keyword_score DOUBLE PRECISION,
    key_person_flag INTEGER DEFAULT 0,
    time_proximity_score DOUBLE PRECISION,
    frequency_anomaly_score DOUBLE PRECISION,
    duplicate_count INTEGER DEFAULT 0,
    cluster_id TEXT,
    is_cluster_representative BOOLEAN DEFAULT FALSE,
    is_duplicate BOOLEAN DEFAULT FALSE,
    processed_at TIMESTAMP
);

CREATE TABLE IF NOT EXISTS analyst_feedback (
    feedback_id SERIAL PRIMARY KEY,
    message_id TEXT,
    query_text TEXT,
    label TEXT,
    relevance DOUBLE PRECISION,
    feedback_type TEXT,
    created_at TIMESTAMP DEFAULT NOW()
);

""" + MESSAGE_TABLE_DDL

if __name__ == "__main__":
    conn = get_connection()
    with conn.cursor() as cur:
        for stmt in SQL.split(";"):
            s = stmt.strip()
            if s:
                cur.execute(s)
    conn.commit()
    conn.close()
    print("entity tables created")
