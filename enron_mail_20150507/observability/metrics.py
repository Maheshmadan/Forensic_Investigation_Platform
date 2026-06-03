"""Normalize metrics for MLflow and pipeline_runs."""

from __future__ import annotations

from typing import Any


def numeric_metrics(data: dict[str, Any] | None) -> dict[str, float]:
    """Extract int/float metrics only (MLflow requirement)."""
    if not data:
        return {}
    out: dict[str, float] = {}
    for key, value in data.items():
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            out[str(key)] = float(value)
    return out


def flatten_counts(prefix: str, data: dict[str, Any] | None) -> dict[str, float]:
    """Map nested count dicts to flat metric names."""
    if not data:
        return {}
    out: dict[str, float] = {}
    for key, value in data.items():
        name = f"{prefix}_{key}" if prefix else str(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            out[name] = float(value)
        elif isinstance(value, dict):
            out.update(flatten_counts(name, value))
    return out


def merge_metric_dicts(*parts: dict[str, Any] | None) -> dict[str, float]:
    merged: dict[str, float] = {}
    for part in parts:
        merged.update(numeric_metrics(part))
        if part:
            merged.update(flatten_counts("", part))
    return merged
