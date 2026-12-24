"""End-game strategy, intentional foul, Foul-Up-3, and clutch FT schemas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class EndGameStrategyRequest(BaseModel):
    startClock: float = Field(ge=0.5, le=300.0)
    marginOff: int = Field(ge=-30, le=30)
    isOt: int = Field(0, ge=0, le=1)
    isHomeOff: int = Field(1, ge=0, le=1)
    isPlayoff: int = Field(0, ge=0, le=1)
    defInBonus: int = Field(0, ge=0, le=1)
    offTimeoutsUsed: int = Field(4, ge=0, le=9)
    defTimeoutsUsed: int = Field(4, ge=0, le=9)
    offPreOrtg: float = 114.0
    defPreOrtg: float = 114.0
    offPreSec: float = 14.2
    defPreSec: float = 14.2
    topK: int = Field(100, ge=20, le=250)
    excludeGameId: str | None = None
    priorW: float = Field(50.0, ge=5.0, le=200.0)
    threePtMult: float = Field(1.0, ge=0.5, le=1.5)
    rimFtMult: float = Field(1.0, ge=0.5, le=1.5)
    tovMult: float = Field(1.0, ge=0.5, le=1.5)


class StrategyPlayRow(BaseModel):
    strategy: str
    paceTier: str
    expectedSec: float
    expectedPPP: float
    tovRisk: float
    localSampleN: int
    expectedWPAfter: float
    expectedWPDelta: float
    clockEffectWPDelta: float
    p0: float
    p1: float
    p2: float
    p3: float


class PaceComparisonRow(BaseModel):
    paceTier: str
    sampleN: int
    avgPossSec: float
    avgPointsOff: float
    tovRate: float
    liveTovRate: float
    threePtRate: float
    rimRate: float
    ftRate: float
    empiricalWinRate: float
    expectedWPDelta: float
    clockOnlyWPDelta: float


class OutcomeBreakdownRow(BaseModel):
    outcome: str
    count: int
    avgPossSec: float
    avgPoints: float
    winRate: float
    wpDelta: float
    share: float


class SimilarGameRow(BaseModel):
    gameId: str
    season: str
    offTricode: str
    defTricode: str
    startClock: float
    marginOffStart: int
    possSeconds: float
    paceTier: str
    outcome: str
    pointsOff: int
    remAvgSecPerPoss: float | None = None
    rem3PARate: float | None = None
    remTOVRate: float | None = None
    offWon: int
    simDistance: float | None = None


class TeamProfileSummary(BaseModel):
    n: int | None = None
    avg_poss_sec_curr: float | None = None
    avg_rem_sec_per_poss: float | None = None
    rem_3pa_rate: float | None = None
    rem_rim_rate: float | None = None
    rem_ft_rate: float | None = None
    rem_tov_rate: float | None = None
    rem_live_tov_rate: float | None = None
    rem_oreb_rate: float | None = None
    rem_ppp: float | None = None


class EndGameStrategyResponse(BaseModel):
    role: Literal["Leading", "Trailing", "Tied"]
    start_clock: float
    margin_off: int
    model_wp: float
    similar_n: int
    similar_win_rate: float
    similar_ci_95: tuple[float, float]
    winners_profile: TeamProfileSummary | dict[str, float]
    losers_profile: TeamProfileSummary | dict[str, float]
    pace_comparison: list[PaceComparisonRow]
    strategy_recommendations: list[StrategyPlayRow]
    top_recommendation: StrategyPlayRow | dict[str, Any]
    outcome_breakdown: list[OutcomeBreakdownRow]
    similar_games: list[SimilarGameRow]


class TrailingFoulRequest(BaseModel):
    secondsRemaining: float = Field(24.0, ge=0.0, le=300.0)
    margin: int = Field(-3, ge=-20, le=20)
    oppInBonus: bool = True
    timeoutsLeft: int = Field(1, ge=0, le=9)
    oppTimeoutsLeft: int = Field(1, ge=0, le=9)
    oppOnFtPct: float | list[float] = 0.78
    ownOffRating: float = 114.0
    oppOffRating: float = 114.0
    isHomeTrailing: int = Field(1, ge=0, le=1)
    isOt: int = Field(0, ge=0, le=1)
    isPlayoff: int = Field(0, ge=0, le=1)
    includeBoundaryAnalysis: bool = True


class TrailingBoundaryAnalysis(BaseModel):
    breakevenClockSec: float | None = None
    breakevenOppFtPct: float | None = None
    clockCurve: list[dict[str, Any]] = Field(default_factory=list)
    ftPctCurve: list[dict[str, Any]] = Field(default_factory=list)
    timeoutSensitivity: dict[str, Any] = Field(default_factory=dict)
    bonusSensitivity: dict[str, Any] = Field(default_factory=dict)


class TrailingFoulResponse(BaseModel):
    recommendation: Literal["INTENTIONAL_FOUL", "DEFEND_STRAIGHT_UP"]
    reason: str
    wpFoul: float
    wpDefend: float
    wpDelta: float
    secondsRemaining: float
    margin: int
    oppInBonus: bool
    timeoutsLeft: int
    effectiveOppFtPct: float
    worstOppFtPct: float
    meanOppFtPct: float | None = None
    clockAfterFoul: float | None = None
    boundaryAnalysis: TrailingBoundaryAnalysis | dict[str, Any] = Field(default_factory=dict)


class FoulUp3Request(BaseModel):
    secondsRemaining: float = Field(10.0, ge=0.5, le=30.0)
    oppFtPct: float = Field(0.80, ge=0.35, le=0.98)
    opp3pPct: float = Field(0.36, ge=0.15, le=0.60)
    opp2pPct: float = Field(0.54, ge=0.30, le=0.75)
    ownFtPct: float = Field(0.82, ge=0.35, le=0.98)
    oppTimeoutsLeft: int = Field(1, ge=0, le=9)
    ownTimeoutsLeft: int = Field(1, ge=0, le=9)
    isHomeLeading: int = Field(1, ge=0, le=1)
    isOt: int = Field(0, ge=0, le=1)
    isPlayoff: int = Field(0, ge=0, le=1)


class FoulUp3Response(BaseModel):
    recommendation: Literal["FOUL_UP_3", "DEFEND_STRAIGHT_UP"]
    reason: str
    wpFoulUp3: float
    wpDefendStraightUp: float
    wpDelta: float
    secondsRemaining: float
    opponentOptimalFt2Choice: str
    breakdown: dict[str, float]
    sensitivity: dict[str, list[dict[str, Any]]]


class FoulTargetsRequest(BaseModel):
    oppOnIds: list[int]
    ownBenchIds: list[int]
    ownOnIds: list[int] | None = None
    seasonYear: str | None = "2026-27"
    topN: int = 5


class FoulTargetRow(BaseModel):
    playerId: int
    playerName: str
    teamTricode: str
    archetype: str
    shrunkClutchFtPct: float
    fatigueAdjFtPct: float
    ebPriorFtPct: float
    rawClutchFtPct: float | None = None
    clutchFta: int
    fatigueMinutesAvg: float
    ballHandlerTouchProb: float
    targetabilityScore: float
    expectedPtsPer2FT: float
    foulRecommendationNote: str


class InbounderRow(BaseModel):
    playerId: int
    playerName: str
    teamTricode: str
    archetype: str
    shrunkClutchFtPct: float
    fatigueAdjFtPct: float
    ebPriorFtPct: float
    rawClutchFtPct: float | None = None
    clutchFta: int
    astPct: float
    usgPct: float
    inboundSafetyScore: float
    expectedPtsPer2FT: float


class FoulTargetsResponse(BaseModel):
    foulTargets: list[FoulTargetRow]
    inboundCandidates: list[InbounderRow]
    ownOnCourtFtSummary: list[InbounderRow]
    bestFoulTarget: FoulTargetRow | dict[str, Any]
    bestInbounder: InbounderRow | dict[str, Any]
    worstTargetableFtPct: float
