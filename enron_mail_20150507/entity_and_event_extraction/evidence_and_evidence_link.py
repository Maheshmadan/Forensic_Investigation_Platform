
import json
import re
from datetime import timezone

import pandas as pd
from dateutil import parser as _dateutil_parser

from .entity import split_sentences
from .groq_client import GroqClient
from .pipeline_helpers import (
    IdGenerator,
    has_negation_near,
    safe_str,
)

MAX_TEXT_CHARS = 6000

EVENT_TAXONOMY = {
    "Approval": {
        "patterns": [
            r"\b(?:I|we)\s+approve\b",
            r"\bapproved\b",
            r"\bauthorization\b",
            r"\bsign[\s-]?off\b",
            r"\bgreen\s+light\b",
            r"\bwe\s+can\s+proceed\b",
            r"\byou\s+are\s+authorized\b",
        ],
        "base_confidence": 0.75,
    },
    "Escalation": {
        "patterns": [
            r"\bescalat(?:e|ed|ing|ion)\b",
            r"\blooping\s+in\s+management\b",
            r"\bcopying\s+the\s+vp\b",
            r"\bsenior\s+(?:leadership|management)\b",
            r"\bbringing\s+this\s+to\b",
        ],
        "base_confidence": 0.75,
    },
    "DeadlineChange": {
        "patterns": [
            r"\bextended\s+to\b",
            r"\bdelayed\s+until\b",
            r"\bnew\s+deadline\b",
            r"\bdeadline\s+is\s+now\b",
        ],
        "base_confidence": 0.75,
    },
    "InvoiceRequest": {
        "patterns": [
            r"\binvoice\b",
            r"\bpayment\s+due\b",
            r"\boutstanding\s+amount\b",
            r"\bplease\s+remit\b",
            r"\boverdue\b",
        ],
        "base_confidence": 0.75,
    },
    "IncidentReport": {
        "patterns": [
            r"\bincident\b",
            r"\boutage\b",
            r"\binjury\b",
            r"\bsystem\s+failure\b",
            r"\breported\s+issue\b",
        ],
        "base_confidence": 0.75,
    },
    "PolicyException": {
        "patterns": [
            r"\bexception\s+granted\b",
            r"\bwaiver\s+approved\b",
            r"\bpolicy\s+exception\b",
            r"\bdeviation\s+authorized\b",
            r"\boverride\b",
        ],
        "base_confidence": 0.75,
    },
    "RegulatoryChange": {
        "patterns": [
            r"\bFERC\b",
            r"\bNYMEX\s+rule\b",
            r"\bSEC\s+filing\b",
            r"\bnew\s+regulation\b",
            r"\bcompliance\s+requirement\b",
        ],
        "base_confidence": 0.75,
    },
}

_EVENT_QUICK_CHECK = re.compile(
    r"approv|authoriz|sign[\s-]?off|green\s+light|escalat|looping\s+in\s+management|"
    r"extended\s+to|new\s+deadline|invoice|payment\s+due|outstanding|remit|overdue|"
    r"incident|outage|injury|failure|waiver|exception|override|FERC|NYMEX|SEC\s+filing",
    re.IGNORECASE,
)


def row_needs_event_scan(text):
    return bool(_EVENT_QUICK_CHECK.search(text))


def _parse_event_date_from_text(text):
    patterns = [
        r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4}\b",
        r"\b\d{1,2}/\d{1,2}/\d{2,4}\b",
        r"\b\d{4}-\d{2}-\d{2}\b",
    ]
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            try:
                dt = _dateutil_parser.parse(m.group(), fuzzy=True)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return dt.date().isoformat()
            except Exception:
                continue
    return None


def _who_from_row(row):
    sender = safe_str(row.get("sender_name")) or safe_str(row.get("from_email"))
    receiver = safe_str(row.get("receiver_names")) or safe_str(row.get("to_email"))
    if sender and receiver:
        return f"{sender} to {receiver[:80]}"
    return sender or receiver or "Unknown party"


def _entity_names(entity_ids, entities_by_id):
    names = []
    for eid in entity_ids:
        ent = entities_by_id.get(eid)
        if ent:
            names.append(ent.get("normalized_value") or ent.get("raw_value", ""))
    result = []
    for n in names:
        if n:
            result.append(n)
    return result[:6]


def build_template_description(
    event_type,
    snippet,
    row,
    event_id,
    message_id,
    entity_names,
):
    """Fallback readable sentence when Groq is unavailable."""
    who = _who_from_row(row)
    when = safe_str(row.get("date_utc")) or "unknown date"
    if entity_names:
        who_entities = ", ".join(entity_names[:3])
    else:
        who_entities = who
    action = snippet[:180].strip().rstrip(".")
    return (
        f"On {when}, {who_entities} — {event_type.lower()}: {action}. "
        f"[{message_id}]"
    )


class EventExtractor:
    """Keyword-based event detection with negation filtering."""

    def __init__(self):
        self.taxonomy = {}
        for event_type, cfg in EVENT_TAXONOMY.items():
            patterns = []
            for p in cfg["patterns"]:
                patterns.append(re.compile(p, re.IGNORECASE | re.DOTALL))
            self.taxonomy[event_type] = {
                "patterns": patterns,
                "base_confidence": cfg["base_confidence"],
            }

    def extract(self, text):
        text = str(text or "")[:MAX_TEXT_CHARS]
        if not text.strip():
            return []

        events = []
        sentences = split_sentences(text)

        for event_type, config in self.taxonomy.items():
            best_match = None
            best_kw = ""
            negation = False

            for pattern in config["patterns"]:
                m = pattern.search(text)
                if not m:
                    continue
                if has_negation_near(text, m.start(), m.end()):
                    negation = True
                    continue
                if best_match is None or len(m.group()) > len(best_match.group()):
                    best_match = m
                    best_kw = m.group(0)

            if not best_match:
                continue

            snippet = text[:400]
            best_kw_lower = best_kw.lower()
            for s in sentences:
                if best_kw_lower in s.lower():
                    snippet = s
                    break

            conf = config["base_confidence"]
            if negation:
                conf = max(0.2, conf - 0.35)

            events.append(
                {
                    "event_type": event_type,
                    "summary": snippet[:500],
                    "confidence": min(0.99, conf),
                    "matched_keywords": [best_kw],
                    "negation_detected": negation,
                }
            )
        return events


class EventDescriptionService:
    """Stage 2: Groq confirmation + description (sequential, rate-limited)."""

    def __init__(self, groq=None, use_groq=True):
        if use_groq:
            if groq:
                self.groq = groq
            else:
                self.groq = GroqClient()
        else:
            self.groq = None

    def confirm_and_describe(
        self,
        event_type,
        text,
        snippet,
        row,
        event_id,
        message_id,
        entity_names,
    ):
        """
        Returns (accepted, description, confidence).
        """
        who = _who_from_row(row)
        when = safe_str(row.get("date_utc"))
        if entity_names:
            entities_str = ", ".join(entity_names)
        else:
            entities_str = "none extracted"

        if not self.groq or not self.groq.available:
            desc = build_template_description(
                event_type, snippet, row, event_id, message_id, entity_names
            )
            return True, desc, 0.65

        yes_no_prompt = (
            f"Does this email contain evidence of a '{event_type}' event?\n"
            f"Sender/receiver: {who}\n"
            f"Snippet: {snippet[:400]}\n"
            f"Answer only: Yes or No, then one short reason."
        )
        yn = self.groq.chat(yes_no_prompt, max_tokens=80)
        if yn and yn.strip().lower().startswith("no"):
            return False, "", 0.0

        desc_prompt = (
            f"Write ONE investigation sentence for a {event_type} event in an email.\n"
            f"Must include: who did what, to whom or about what, date if known ({when}), "
            f"and end with exactly [{message_id}].\n"
            f"People/orgs from NLP: {entities_str}\n"
            f"Sender context: {who}\n"
            f"Email excerpt:\n{snippet[:600]}\n"
            f"Rules: third person, no bullet points, no JSON."
        )
        desc = self.groq.chat(desc_prompt, max_tokens=200)
        if desc and f"[{event_id}" in desc:
            return True, desc.strip(), 0.88

        desc = build_template_description(
            event_type, snippet, row, event_id, message_id, entity_names
        )
        return True, desc, 0.72


def extract_events_for_message(
    text,
    row,
    entity_rows,
    entity_ids,
    body_used,
    extracted_at,
    id_gen,
    extractor=None,
    describer=None,
):
    """Extract events for one message; link entity_ids from same pass."""
    if not extractor:
        extractor = EventExtractor()
    if not describer:
        describer = EventDescriptionService()

    message_id = safe_str(row.get("message_id"))
    thread_id = safe_str(row.get("thread_id"))
    if not text.strip() or not row_needs_event_scan(text):
        return []

    entities_by_id = {}
    for e in entity_rows:
        entities_by_id[e["entity_id"]] = e
    entity_names = _entity_names(entity_ids, entities_by_id)

    msg_date = safe_str(row.get("date_utc"))
    events_out = []

    for e in extractor.extract(text):
        if e.get("negation_detected"):
            continue

        event_id = id_gen.next_event()
        explicit_ts = _parse_event_date_from_text(e["summary"])
        inferred = explicit_ts is None
        if explicit_ts:
            event_ts = explicit_ts
        elif msg_date:
            event_ts = msg_date
        else:
            event_ts = ""

        accepted, description, conf = describer.confirm_and_describe(
            e["event_type"],
            text,
            e["summary"],
            row,
            event_id,
            message_id,
            entity_names,
        )
        if not accepted or not description:
            continue

        if "[" not in description or "MSG" not in description:
            description = build_template_description(
                e["event_type"],
                e["summary"],
                row,
                event_id,
                message_id,
                entity_names,
            )

        events_out.append(
            {
                "event_id": event_id,
                "event_type": e["event_type"],
                "event_description": description,
                "event_timestamp": event_ts,
                "event_timestamp_inferred": inferred,
                "confidence_score": round(conf, 3),
                "source_message_id": message_id,
                "thread_id": thread_id,
                "involved_entity_ids": json.dumps(entity_ids),
                "event_chain_id": "",
                "chain_position": "",
                "body_used": body_used,
                "keyword_matched": ", ".join(e.get("matched_keywords", [])),
                "negation_detected": False,
                "extracted_at": extracted_at,
            }
        )

    return events_out
