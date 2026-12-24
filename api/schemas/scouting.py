"""Opponent late-game vulnerability & star-resting rotation schemas."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class TeamVulnerabilityRanks(BaseModel):
    vulnerabilityRank: int
    lateTovRank: int
    opp3pAllowedRank: int
    oppRimAllowedRank: int
    weakestFtRank: int
    leadBlownRank: int
    totalTeams: int


class TeamVulnerabilityResponse(BaseModel):
    teamTricode: str
    seasonRequested: str
    seasonUsed: str
    smallSampleWarning: bool
    vulnerabilityScore: float
    vulnerabilityTier: str
    primaryAttackTactic: str
    recommendations: list[str]
    vulnerabilitySummary: str
    lateOffPoss: int
    clutchNetRating: float
    shrunkClutchNetRating: float
    lateTovRate: float
    lateLiveTovRate: float
    oppLate3pPctAllowed: float
    oppLateRimPctAllowed: float
    lateFtPct: float
    shrunkLeadBlownRate: float
    leadBlownCount: int
    leadUp5Games: int
    comebackWinRate: float
    worstClosingLineup: str
    worstClosingLineupNetRtg: float
    worstClosingPlayers: str
    leagueRanks: TeamVulnerabilityRanks
    leagueComparison: list[dict[str, Any]] = Field(default_factory=list)


class QuarterWindowItem(BaseModel):
    period: int
    quarterLabel: str
    restStartElapsedMin: float
    restEndElapsedMin: float
    restStartClockSec: float
    restEndClockSec: float
    clockWindowStart: str
    clockWindowEnd: str
    windowAvgStarOffPct: float
    primaryWindowMetric: str
    qtrNonStarNetRatingGap: float


class RotationTimelineBin(BaseModel):
    period: int
    quarterLabel: str
    binIdx: int
    gameElapsedMin: float
    clockBinLabel: str
    starOffPct: float
    primaryStarOffPct: float
    avgStarsOn: float
    sampleMinutes: float
    isPrimaryRestWindow: bool


class OpponentRotationsResponse(BaseModel):
    teamTricode: str
    seasonRequested: str
    seasonUsed: str
    starNames: str
    primaryStarName: str
    primaryWindowMetric: str
    starOnNetRating: float
    nonStarNetRating: float
    nonStarNetRatingGap: float
    nonStarPoss: int
    quarterWindows: list[QuarterWindowItem]
    timeline: list[RotationTimelineBin]


class StarRestAlertResponse(BaseModel):
    alert: bool
    status: str
    inWindowNow: bool
    isUpcoming: bool
    oppTeam: str
    period: int
    clockSec: float
    secondsUntilWindow: float | None = None
    windowPeriod: int | None = None
    clockWindowStart: str
    clockWindowEnd: str
    expectedStarOffPct: float
    nonStarNetRatingGap: float
    starNames: str
    primaryWindowMetric: str
    alertMessage: str
