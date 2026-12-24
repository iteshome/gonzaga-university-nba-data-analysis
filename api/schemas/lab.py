"""Model Lab schemas for judge evidence views."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel


class FatiguePlayerOption(BaseModel):
    playerId: int
    playerName: str
    teamTricode: str
    fatigueOutlierType: str
    totalFGA: int


class PlayerFatigueDetailResponse(BaseModel):
    playerSummary: dict[str, Any]
    curvePoints: list[dict[str, Any]]
    outlierPool: list[dict[str, Any]]


class H2HPairsResponse(BaseModel):
    mode: Literal["defender", "offender"]
    playerName: str
    minPoss: int
    totalMatchingPairs: int
    items: list[dict[str, Any]]


class WpReplayPoint(BaseModel):
    period: int
    startClock: float
    clockFormatted: str
    offTricode: str
    defTricode: str
    marginOffStart: int
    possSeconds: float
    outcome: str
    predOffWP: float
    homeWP: float
    wpAfterOff: float | None = None
    wpDeltaOff: float | None = None


class WpReplayResponse(BaseModel):
    gameId: str
    homeTricode: str
    awayTricode: str
    gameDate: str
    finalScoreHome: int
    finalScoreAway: int
    trajectory: list[WpReplayPoint]
