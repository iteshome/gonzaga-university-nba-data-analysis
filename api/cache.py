"""Two-tier TTL caches with single-flight async locks for live NBA feeds."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

from cachetools import TTLCache


class LiveFeedCache:
    """Thread-safe/async-coordinated cache for NBA scoreboard slate and game BoxScore+PBP payloads."""

    def __init__(self) -> None:
        self.slate_cache: TTLCache[str, dict[str, Any]] = TTLCache(maxsize=4, ttl=10.0)
        self.slate_stale: dict[str, Any] | None = None
        # Tier B stores raw game payloads with explicit fetched_at timestamps for dynamic status TTLs
        self.game_raw_cache: dict[str, dict[str, Any]] = {}
        self.slate_lock = asyncio.Lock()
        self.game_locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)

    @staticmethod
    def ttl_for_status(status: int) -> float:
        if status == 2:
            return 8.0
        if status == 1:
            return 30.0
        return 1800.0

    @staticmethod
    def now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()
