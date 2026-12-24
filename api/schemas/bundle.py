"""Coach Sideline composite bundle Pydantic v2 schemas (canonical contract lock #1)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from api.schemas.clutch import (
    EndGameStrategyResponse,
    FoulTargetsResponse,
    FoulUp3Response,
    TrailingFoulResponse,
)
from api.schemas.coaching import (
    AttackAlertItem,
    SubstitutionRecommendResponse,
    TimeoutTriggerResponse,
)
from api.schemas.common import SubstitutionWeightsSchema
from api.schemas.live import LiveGameStateResponse
from api.schemas.scouting import StarRestAlertResponse


class EndgameQuickCallSchema(BaseModel):
    strategySummary: EndGameStrategyResponse | None = None
    trailingFoul: TrailingFoulResponse | None = None
    foulUp3: FoulUp3Response | None = None


class CoachBundleRequest(BaseModel):
    gameId: str
    coachSide: Literal["Home", "Away"] = "Home"
    period: int | None = Field(None, ge=1, le=10)
    clockSec: float | None = Field(None, ge=0.0, le=720.0)
    weights: SubstitutionWeightsSchema = Field(default_factory=SubstitutionWeightsSchema)
    includeEndgameSummary: bool = True
    includeBoundaryAnalysis: bool = False
    forceRefresh: bool = False

    @model_validator(mode="after")
    def _validate_period_clock(self) -> "CoachBundleRequest":
        if self.period is not None and self.clockSec is not None:
            max_sec = 300.0 if self.period >= 5 else 720.0
            if not (0.0 <= self.clockSec <= max_sec):
                raise ValueError(f"clockSec ({self.clockSec}) must be within 0..{max_sec}s for period {self.period}")
        return self


class CoachSidelineBundleResponse(BaseModel):
    gameState: LiveGameStateResponse
    coachSide: Literal["Home", "Away"]
    ownTricode: str
    oppTricode: str
    ownScore: int
    oppScore: int
    ownMargin: int
    ownTimeoutsRemaining: int
    oppTimeoutsRemaining: int
    oppRecentRun: int
    ownBenchIds: list[int]
    substitution: SubstitutionRecommendResponse | None = None
    substitutionStatus: Literal["READY", "WAITING_5V5_LOCK", "PRE_TIPOFF", "UNMATCHED_ROSTER"]
    timeoutTrigger: TimeoutTriggerResponse | None = None
    attackAlerts: list[AttackAlertItem] = Field(default_factory=list)
    starRestAlert: StarRestAlertResponse | None = None
    endgameQuickCall: EndgameQuickCallSchema | None = None
    foulTargetsQuick: FoulTargetsResponse | None = None
