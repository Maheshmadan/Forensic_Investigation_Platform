"""High-resolution timing helpers for pipeline stages."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class StageTimer:
    """Accumulates named stage durations in seconds."""

    stages: dict[str, float] = field(default_factory=dict)

    def record(self, name: str, duration_sec: float) -> None:
        self.stages[name] = round(float(duration_sec), 6)

    def merge(self, other: dict[str, float]) -> None:
        for k, v in other.items():
            self.record(k, v)

    def as_metrics(self, *, suffix: str = "_duration_sec") -> dict[str, float]:
        return {f"{k}{suffix}" if not k.endswith(suffix) else k: float(v) for k, v in self.stages.items()}


class Timer:
    """Context manager for a single timed block."""

    __slots__ = ("name", "_start", "elapsed")

    def __init__(self, name: str) -> None:
        self.name = name
        self._start = 0.0
        self.elapsed = 0.0

    def __enter__(self) -> Timer:
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.elapsed = round(time.perf_counter() - self._start, 6)


def elapsed_since(start: float) -> float:
    return round(time.perf_counter() - start, 6)
