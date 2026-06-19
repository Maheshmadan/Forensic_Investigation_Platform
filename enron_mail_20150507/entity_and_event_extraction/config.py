"""Hardcoded case templates for clustering (Section 2)."""

CASE_TEMPLATES = [
    {
        "case_category": "Invoice Dispute",
        "allegation_keywords": [
            "invoice",
            "payment",
            "billing",
            "overdue",
            "amount",
            "remit",
            "outstanding",
        ],
        "incident_date": "2001-06-07",
        "date_range_start": "2001-01-01",
        "date_range_end": "2001-12-31",
        "priority": "High",
    },
    {
        "case_category": "Safety Incident",
        "allegation_keywords": [
            "injury",
            "accident",
            "incident",
            "outage",
            "failure",
            "reported",
            "hazard",
            "pipeline",
            "shutdown",
            "spill",
            "emergency",
            "explosion",
            "regulatory",
        ],
        "incident_date": "2001-08-20",
        "date_range_start": "2001-01-01",
        "date_range_end": "2001-12-31",
        "priority": "High",
    },
    {
        "case_category": "Policy Exception",
        "allegation_keywords": [
            "exception",
            "waiver",
            "override",
            "deviation",
            "special case",
            "exempt",
            "bypass",
        ],
        "incident_date": "2001-06-07",
        "date_range_start": "2001-01-01",
        "date_range_end": "2001-12-31",
        "priority": "Medium",
    },
]

EVIDENCE_MIN_SCORE = 0.50
KEYWORD_MIN_FLOOR = 0.10
CLUSTER_MIN_SCORE = 0.50
MAX_CHAIN_GAP_DAYS = 21

# Coherence gates for case/chain formation (Module 5.3) and evidence linking (5.4).
MIN_CHAIN_MESSAGES = 3
MIN_CHAIN_EVENTS = 2
MIN_DISTINCT_PARTICIPANTS = 2
KEYWORD_TOPIC_FLOOR = 0.20
