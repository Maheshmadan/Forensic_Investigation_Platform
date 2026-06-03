"""
Module 5.5 - Timeline Reconstruction (CSV variant).

Read-only consumer of the Module 5.3 / 5.4 outputs. Given a case_id it reconstructs
the investigation chain by traversing:

    cases -> case_events -> events
          -> evidence_links -> messages
          -> evidence_chain (message-to-message order)
          -> message_participants -> participants
          -> analyst_notes

It regenerates nothing (module separation, spec Section 9) and emits exactly the
Step 10 JSON contract:

    {
      "case_id": "", "case_name": "",
      "date_range": {"start": "", "end": ""},
      "participants": [],
      "timeline": [ {"event_id":"", "timestamp":"", "summary":"",
                     "supporting_messages":[{"message_id":"", "citation":""}]} ],
      "analyst_assessment": "",
      "citations": []
    }

Usage:
    python -m entity_and_event_extraction.timeline --case-id CASE001
    python -m entity_and_event_extraction.timeline --case-id CASE001 --out outputs/timeline_CASE001.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from .pipeline_helpers import safe_str

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parent
SNIPPET_CHARS = 200


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


def _position(value: Any) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


class _Tables:
    """Lazy bundle of all CSV tables Module 5.5 consumes."""

    def __init__(self, base_dir: Path = BASE_DIR, repo_root: Path = REPO_ROOT):
        self.cases = _read_csv(base_dir / "cases.csv")
        self.case_events = _read_csv(base_dir / "case_events.csv")
        self.events = _read_csv(base_dir / "events.csv")
        self.evidence_links = _read_csv(base_dir / "evidence_links.csv")
        self.evidence_chain = _read_csv(base_dir / "evidence_chain.csv")
        self.notes = _read_csv(base_dir / "analyst_notes.csv")
        self.entities = _read_csv(base_dir / "entities.csv")
        self.messages = _read_csv(repo_root / "effective_body.csv")
        self.msg_participants = _read_csv(repo_root / "message_participants.csv")
        self.participants = _read_csv(repo_root / "participants.csv")
        self._msg_index = (
            self.messages.set_index("message_id", drop=False)
            if not self.messages.empty and "message_id" in self.messages.columns
            else None
        )

    def message(self, message_id: str) -> dict[str, Any]:
        if self._msg_index is None or message_id not in self._msg_index.index:
            return {}
        row = self._msg_index.loc[message_id]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        return row.to_dict()


def _citation_for(tables: _Tables, message_id: str) -> str:
    msg = tables.message(message_id)
    subject = safe_str(msg.get("subject"))[:80]
    date = safe_str(msg.get("date_utc"))
    if subject and date:
        return f"[{message_id}] {subject} ({date})"
    if date:
        return f"[{message_id}] ({date})"
    return f"[{message_id}]"


def _participant_lookup(tables: pd.DataFrame) -> dict[str, dict[str, str]]:
    lookup: dict[str, dict[str, str]] = {}
    if tables.empty:
        return lookup
    for _, p in tables.iterrows():
        pid = safe_str(p.get("participant_id"))
        if not pid:
            continue
        email = (
            safe_str(p.get("normalized_email"))
            or safe_str(p.get("email_address"))
            or safe_str(p.get("email"))
        )
        name = safe_str(p.get("display_name")) or safe_str(p.get("raw_name")) or email
        lookup[pid] = {"participant_id": pid, "display_name": name, "email": email}
    return lookup


def _case_participants(
    tables: _Tables, message_ids: list[str]
) -> list[dict[str, str]]:
    if tables.msg_participants.empty or not message_ids:
        return []
    sub = tables.msg_participants[
        tables.msg_participants["message_id"].astype(str).isin(message_ids)
    ]
    if sub.empty:
        return []
    plookup = _participant_lookup(tables.participants)
    roles_by_pid: dict[str, set[str]] = {}
    for _, mp in sub.iterrows():
        pid = safe_str(mp.get("participant_id"))
        if not pid:
            continue
        roles_by_pid.setdefault(pid, set()).add(safe_str(mp.get("role")))
    out: list[dict[str, str]] = []
    for pid, roles in roles_by_pid.items():
        info = plookup.get(pid, {"participant_id": pid, "display_name": pid, "email": ""})
        out.append({**info, "roles": sorted(r for r in roles if r)})
    out.sort(key=lambda r: r["display_name"].lower())
    return out


def _analyst_assessment(notes: pd.DataFrame, case_id: str) -> str:
    if notes.empty:
        return ""
    case_notes = notes[notes["case_id"].astype(str) == case_id]
    if case_notes.empty:
        return ""
    if "event_id" in case_notes.columns:
        case_level = case_notes[
            case_notes["event_id"].isna()
            | (case_notes["event_id"].astype(str).str.strip().isin(["", "nan"]))
        ]
        if not case_level.empty:
            return safe_str(case_level.iloc[0].get("note_text"))
    return safe_str(case_notes.iloc[0].get("note_text"))


def build_timeline(
    case_id: str,
    base_dir: Path = BASE_DIR,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Reconstruct the Step 10 timeline JSON for one case_id from CSV tables."""
    tables = _Tables(base_dir, repo_root)

    if tables.cases.empty or "case_id" not in tables.cases.columns:
        raise SystemExit("cases.csv is missing or empty - run the pipeline first.")
    case_match = tables.cases[tables.cases["case_id"].astype(str) == case_id]
    if case_match.empty:
        available = ", ".join(tables.cases["case_id"].astype(str).tolist()[:10])
        raise SystemExit(f"case_id {case_id} not found. Available: {available}")
    case = case_match.iloc[0].to_dict()

    ordered_event_ids: list[str] = []
    if not tables.case_events.empty and "case_id" in tables.case_events.columns:
        ce = tables.case_events[tables.case_events["case_id"].astype(str) == case_id]
        ce = ce.sort_values("sequence_position", key=lambda s: s.map(_position))
        ordered_event_ids = [safe_str(x) for x in ce["event_id"].tolist() if safe_str(x)]
    if not ordered_event_ids and not tables.events.empty:
        ev = tables.events[tables.events["event_chain_id"].astype(str) == case_id]
        ev = ev.sort_values("chain_position", key=lambda s: s.map(_position))
        ordered_event_ids = [safe_str(x) for x in ev["event_id"].tolist() if safe_str(x)]

    events_by_id = (
        tables.events.set_index("event_id", drop=False).to_dict("index")
        if not tables.events.empty
        else {}
    )

    el = (
        tables.evidence_links[tables.evidence_links["case_id"].astype(str) == case_id]
        if not tables.evidence_links.empty
        else pd.DataFrame()
    )
    msgs_by_event: dict[str, list[str]] = {}
    all_case_messages: list[str] = []
    if not el.empty:
        for _, r in el.iterrows():
            mid = safe_str(r.get("message_id"))
            eid = safe_str(r.get("event_id"))
            if mid and mid not in all_case_messages:
                all_case_messages.append(mid)
            if eid and mid:
                msgs_by_event.setdefault(eid, [])
                if mid not in msgs_by_event[eid]:
                    msgs_by_event[eid].append(mid)

    timeline: list[dict[str, Any]] = []
    for eid in ordered_event_ids:
        ev = events_by_id.get(eid, {})
        support_ids = list(msgs_by_event.get(eid, []))
        src_mid = safe_str(ev.get("source_message_id"))
        if src_mid and src_mid not in support_ids:
            support_ids.insert(0, src_mid)
            if src_mid not in all_case_messages:
                all_case_messages.append(src_mid)
        supporting = [
            {"message_id": mid, "citation": _citation_for(tables, mid)}
            for mid in support_ids
        ]
        timeline.append(
            {
                "event_id": eid,
                "event_type": safe_str(ev.get("event_type")),
                "timestamp": safe_str(ev.get("event_timestamp")),
                "summary": safe_str(ev.get("event_description")),
                "supporting_messages": supporting,
            }
        )

    participants = _case_participants(tables, all_case_messages)
    citations = [_citation_for(tables, mid) for mid in all_case_messages]

    return {
        "case_id": case_id,
        "case_name": safe_str(case.get("case_name")),
        "case_category": safe_str(case.get("case_category")),
        "date_range": {
            "start": safe_str(case.get("date_start")),
            "end": safe_str(case.get("date_end")),
        },
        "chain_status": safe_str(case.get("chain_status")),
        "cluster_score": case.get("cluster_score"),
        "participants": participants,
        "timeline": timeline,
        "analyst_assessment": _analyst_assessment(tables.notes, case_id),
        "citations": citations,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Module 5.5 timeline (CSV).")
    parser.add_argument("--case-id", required=True, help="e.g. CASE001")
    parser.add_argument("--out", default=None, help="output JSON path")
    args = parser.parse_args()

    result = build_timeline(args.case_id)
    out_path = (
        Path(args.out)
        if args.out
        else BASE_DIR / "outputs" / f"timeline_{args.case_id}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=str, ensure_ascii=False)
    print(f"[TIMELINE 5.5] {args.case_id}: {len(result['timeline'])} events, "
          f"{len(result['participants'])} participants -> {out_path}")


if __name__ == "__main__":
    main()
