"""Common result container and shared helpers for BookSum v3.5 Mode Engines."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class ModeResult:
    """Standardized output payload returned by every BookSum v3.5 mode engine."""

    mode: str
    summary: str
    status_code: str = "OK"
    book_id: str = ""
    book_sha256: str = ""
    genre: str = "non_fiction"
    route: str = ""
    index_cache_hit: bool = False
    l1_cache_hit: bool = False
    target_words: int | None = None
    citations: list[dict[str, Any]] = field(default_factory=list)
    verification: dict[str, Any] = field(default_factory=dict)
    call_logs: list[dict[str, Any]] = field(default_factory=list)
    latency_s: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
