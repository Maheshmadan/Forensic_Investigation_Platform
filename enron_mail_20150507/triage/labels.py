"""Triage label constants and parsing."""

from __future__ import annotations

VALID_LABELS = {"Relevant", "Irrelevant", "Needs Review"}


def parse_label(text: str | None) -> str:
    if not text:
        return "Needs Review"
    t = text.strip()
    for label in VALID_LABELS:
        if label.lower() in t.lower():
            return label
    if "review" in t.lower():
        return "Needs Review"
    if "irrelevant" in t.lower():
        return "Irrelevant"
    if "relevant" in t.lower():
        return "Relevant"
    return "Needs Review"
