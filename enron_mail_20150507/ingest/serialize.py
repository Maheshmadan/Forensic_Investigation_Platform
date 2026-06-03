"""Make ingest/API payloads JSON-serializable."""

from __future__ import annotations

from typing import Any

import pandas as pd


def api_safe_value(value: Any) -> Any:
    if isinstance(value, pd.DataFrame):
        return {"row_count": int(len(value)), "columns": list(value.columns)}
    if isinstance(value, pd.Series):
        return value.to_dict()
    if isinstance(value, dict):
        return {str(k): api_safe_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [api_safe_value(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def api_safe_stats(stats: dict[str, Any]) -> dict[str, Any]:
    return api_safe_value(stats)
