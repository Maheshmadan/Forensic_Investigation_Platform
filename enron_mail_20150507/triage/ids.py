
from __future__ import annotations

import re
from typing import Any

def normalize_csv_id(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() in ("na", "nan", "none"):
        return None
    return s


def parse_int_id(val: Any) -> int | None:
    s = normalize_csv_id(val)
    if not s:
        return None
    m = re.search(r"(\d+)$", s)
    return int(m.group(1)) if m else None
