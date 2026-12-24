"""Substitution, lineup guardrails, timeout triggers, and attack alerts schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from api.schemas.common import SubstitutionWeightsSchema
from api.schemas.live import FatigueStateItem


class OnCourtPlayerRow(BaseModel):
    playerId: int
    playerName: str
    archetype: str
    isStar: bool
    gatoradeScore: float
    hydrationTier: Literal["PEAK", "NORMAL", "FATIGUED", "REDLINE"]
    contMin: float
    cumMin: float
    fouls: int
    heightInches: float | None = None
    heightFormatted: str
    wingspanInches: float | None = None
    avgSpeed: float | None = None
    netRating: float


class SwapRecommendationRow(BaseModel):
    subInId: int
    subIn: str
    subInArch: str
    subInGatorade: float
    subInHeight: str
    subInWingspan: float | None = None
    subInSpeed: float | None = None
    subOutId: int
    subOut: str
    subOutGatorade: float
    talentDiff: float
    gatoradeDiff: float
    matchupBonus: float
    starAttackBonus: float
    rawNetSwing100: float
    rimProtectorsAfter: int
    shootersAfter: int
    guardrailPenalty: float
    guardrailFlags: list[str]
    estNetSwing100: float
    targetOpp: str
    rationale: str


class SubstitutionContext(BaseModel):
    seasonYear: str
    ownTeam: str
    oppTeam: str
    period: int
    clockSec: float
    scoreMargin: int
    ownStarsOn: int
    oppStarsOn: int
    oppStarsResting: list[str]
    isStarRestingWindow: bool
    ownAvgNet: float
    oppAvgNet: float
    ownAvgGatorade: float
    oppAvgGatorade: float
    oppMinGatorade: float
    ownRimProtectorsOn: int
    ownShootersOn: int
    oppRimProtectorsOn: int
    oppShootersOn: int


class SubstitutionRecommendRequest(BaseModel):
    seasonYear: str = "2026-27"
    ownTeam: str
    oppTeam: str
    ownOnIds: list[int] = Field(min_length=5, max_length=5)
    oppOnIds: list[int] = Field(min_length=5, max_length=5)
    playerFatigueState: dict[str, FatigueStateItem] = Field(default_factory=dict)
    recentOppSubInId: int | None = None
    gamePeriod: int = Field(2, ge=1, le=10)
    clockSec: float = Field(360.0, ge=0.0, le=720.0)
    scoreMargin: int = 0
    activeOwnIds: list[int] | None = None
    activeOppIds: list[int] | None = None
    foulsMap: dict[str, int] = Field(default_factory=dict)
    weights: SubstitutionWeightsSchema = Field(default_factory=SubstitutionWeightsSchema)
    includeAllSwaps: bool = False

    @model_validator(mode="after")
    def _validate_period_clock(self) -> "SubstitutionRecommendRequest":
        max_sec = 300.0 if self.gamePeriod >= 5 else 720.0
        if self.clockSec > max_sec:
            raise ValueError(f"clockSec ({self.clockSec}) cannot exceed {max_sec}s for gamePeriod {self.gamePeriod}")
        return self


class SubstitutionRecommendResponse(BaseModel):
    context: SubstitutionContext
    ownOnCourt: list[OnCourtPlayerRow]
    oppOnCourt: list[OnCourtPlayerRow]
    topSubInRecommendations: list[SwapRecommendationRow]
    allSwapRecommendations: list[SwapRecommendationRow] = Field(default_factory=list)
    unmatchedPlayerIds: list[int] = Field(default_factory=list)
    warning: str | None = None


class LineupGuardrailsRequest(BaseModel):
    seasonYear: str = "2026-27"
    playerIds: list[int] = Field(min_length=1, max_length=5)
    rimPenalty: float = 2.50
    spacingPenaltyPerShortfall: float = 1.25
    minRimProtectors: int = 1
    minShooters: int = 3


class LineupGuardrailsResponse(BaseModel):
    rimProtectorsAfter: int
    shootersAfter: int
    hasRimProtection: bool
    hasAdequateSpacing: bool
    rimPenalty: float
    spacingPenalty: float
    guardrailPenalty: float
    guardrailFlags: list[str]
    guardrailNote: str


class TimeoutTriggerRequest(BaseModel):
    ownOnIds: list[int]
    fatigueState: dict[str, FatigueStateItem] = Field(default_factory=dict)
    oppScoringRun: int = 0
    margin: int = 0
    period: int = Field(ge=1, le=10)
    clockSec: float = Field(ge=0.0, le=720.0)
    timeoutsRemaining: int = Field(ge=0, le=9)

    @model_validator(mode="after")
    def _validate_period_clock(self) -> "TimeoutTriggerRequest":
        max_sec = 300.0 if self.period >= 5 else 720.0
        if self.clockSec > max_sec:
            raise ValueError(f"clockSec ({self.clockSec}) cannot exceed {max_sec}s for period {self.period}")
        return self


class TimeoutTriggerResponse(BaseModel):
    shouldCallTimeout: bool
    urgency: Literal["LOW", "MEDIUM", "HIGH"]
    avgHydration: float
    minHydration: float
    starAvgHydration: float | None = None
    oppScoringRun: int
    estimatedHydrationGain: float
    timeoutsRemaining: int
    fatiguedPlayers: list[str]
    rationale: str


class AttackAlertsRequest(BaseModel):
    ownOnIds: list[int]
    oppOnIds: list[int]
    ownBenchIds: list[int] = Field(default_factory=list)
    seasonYear: str | None = "2026-27"
    thresholdHeightIn: float = 2.0
    minGames: int = 10
    minTallerFga: int | None = None
    maxAlerts: int = 5


class AttackAlertItem(BaseModel):
    alertType: str
    attackerId: int
    attackerName: str
    attackerTeam: str
    attackerArchetype: str
    attackerHeight: str
    attackerHeightIn: float
    attackerWingspanIn: float | None = None
    attackerOnCourt: bool
    defenderId: int
    defenderName: str
    defenderTeam: str
    defenderArchetype: str
    defenderHeight: str
    defenderHeightIn: float
    defenderWingspanIn: float | None = None
    heightDeltaIn: float
    wingspanDeltaIn: float | None = None
    expectedEfgBoost: float
    expectedPts100Boost: float
    defenderSampleFGA: int
    alertScore: float
    headline: str
    reason: str


class AttackAlertsResponse(BaseModel):
    alerts: list[AttackAlertItem]
