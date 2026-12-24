"""GM Front Office War Room schemas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class GmClosingComboRow(BaseModel):
    lineupNames: str
    fullNames: str
    playerIds: list[int]
    avgShrunkNetRtg: float
    rimProtectors: int
    shooters: int
    minClutchFtPct: float
    huntedDefenders: int
    avgResilience: float
    guardrailPenalty: float
    guardrailFlags: list[str]
    isFullyBalanced: bool
    closingScore: float


class GmRosterPlayerRow(BaseModel):
    playerId: int
    playerName: str
    teamTricode: str
    archetype: str
    minPerGame: float
    shrunkNetRating: float
    isRimProtector: bool
    isPerimeterShooter: bool
    shrunkClutchFtPct: float
    staminaResilience: float
    isPlayoffHunted: bool
    isClutchFtLiability: bool
    heightInches: float | None = None
    heightFormatted: str
    wingspanInches: float | None = None
    avgSpeed: float | None = None
    vsTallerFGA: float | None = None
    vsTallerEfgDelta: float | None = None
    vsTallerPts100Delta: float | None = None


class GmRosterAuditResponse(BaseModel):
    teamTricode: str
    seasonYear: str
    totalCombos: int
    viableBalancedCount: int
    rimProtectorCount: int
    shooterCount: int
    ftLiabilityCount: int
    nonStarNetRatingGap: float
    bestOverallClosing: GmClosingComboRow | dict[str, Any]
    bestBalancedClosing: GmClosingComboRow | dict[str, Any]
    gmDiagnoses: list[str]
    combosDf: list[GmClosingComboRow]
    huntedPlayersDf: list[GmRosterPlayerRow]
    rosterAuditDf: list[GmRosterPlayerRow]
    vulnerabilityCard: dict[str, Any] = Field(default_factory=dict)


class GmSwapRequest(BaseModel):
    ownTeam: str
    outPlayerId: int
    inPlayerId: int
    seasonYear: str = "2026-27"
    rivalTeams: list[str] = Field(default_factory=lambda: ["OKC", "BOS", "CLE", "DEN"])
    topNRotation: int = Field(9, ge=7, le=10)


class GmSwapSimulationResponse(BaseModel):
    ownTeam: str
    seasonYear: str
    outPlayer: dict[str, Any]
    inPlayer: dict[str, Any]
    closingScoreDelta: float
    viableBalancedDelta: int
    netRtgDelta: float
    resilienceDelta: float
    clutchFtDelta: float
    guardrailRepaired: bool
    beforeSummary: dict[str, Any]
    afterSummary: dict[str, Any]
    contenderFitDf: list[dict[str, Any]]


class GmSpecialistRow(BaseModel):
    playerId: int
    playerName: str
    teamTricode: str
    archetype: str
    minPerGame: float
    shrunkNetRating: float
    staminaResilience: float
    shrunkClutchFtPct: float
    fg3aShare: float | None = None
    heightFormatted: str
    heightVsPeerIn: float | None = None
    wingspanVsPeerIn: float | None = None
    speedVsPeerMph: float | None = None
    isPlayoffHunted: bool
    workhorseScore: float | None = None
    lengthOutlierScore: float | None = None
    unhackable3DScore: float | None = None
    gmCompositeScore: float | None = None


class GmSpecialistsResponse(BaseModel):
    seasonYear: str
    category: Literal["ALL", "STAMINA_WORKHORSES", "LENGTH_OUTLIERS", "CLOSING_3D_FT"]
    items: list[GmSpecialistRow]
