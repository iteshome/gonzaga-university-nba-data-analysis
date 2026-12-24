"""Live scoreboard slate and game state Pydantic v2 schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class LiveSlateItem(BaseModel):
    gameId: str
    gameStatus: int
    period: int | None = None
    defaultTargetPeriod: int = 4
    awayTricode: str
    homeTricode: str
    awayScore: int
    homeScore: int
    label: str
    source: Literal["today_scoreboard", "recent_2026_27"]


class SlateResponse(BaseModel):
    items: list[LiveSlateItem]
    degraded: bool = False
    liveFeedStatus: Literal["LIVE_OK", "FALLBACK_2026_27"]
    cachedAtIso: str


class InactivePlayer(BaseModel):
    playerId: int
    name: str
    reason: str


class FatigueStateItem(BaseModel):
    contSec: float
    cumSec: float
    recentBenchSec: float


class LiveGameStateResponse(BaseModel):
    gameId: str
    gameStatus: int
    gameStatusText: str
    homeTeamId: int
    awayTeamId: int
    homeTricode: str
    awayTricode: str
    scoreHome: int
    scoreAway: int
    period: int
    clockSec: float
    clockFormatted: str
    maxPeriodInGame: int
    elapsedGameSec: float
    isClutchWindow: bool
    possessionTeamId: int
    homeActiveIds: list[int]
    awayActiveIds: list[int]
    homeInactive: list[InactivePlayer]
    awayInactive: list[InactivePlayer]
    homeOnIds: list[int]
    awayOnIds: list[int]
    lastSubInHome: int | None = None
    lastSubInAway: int | None = None
    fatigueState: dict[str, FatigueStateItem]
    foulsMap: dict[str, int]
    homeInBonus: int
    awayInBonus: int
    homeTimeoutsUsed: int
    awayTimeoutsUsed: int
    homeTimeoutsRemaining: int
    awayTimeoutsRemaining: int
    homeRecentRun: int
    awayRecentRun: int
    homeUnansweredRun: int
    awayUnansweredRun: int
    homeLast3MinPts: int
    awayLast3MinPts: int
    homeLast3MinNet: int
    awayLast3MinNet: int
    lastScoringTeamId: int
    homePreORtg: float
    awayPreORtg: float
    homePreSec: float
    awayPreSec: float
    totalActions: int
    replayedActions: int
    cacheHit: bool = False
