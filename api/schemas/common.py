"""Shared schemas: health, metadata, and 9-field SubstitutionWeights."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class SubstitutionWeightsSchema(BaseModel):
    talent_weight: float = Field(0.77, ge=0.0, le=2.0)
    star_attack_weight: float = Field(1.47, ge=0.0, le=4.0)
    fatigue_weight: float = Field(1.00, ge=0.0, le=3.0)
    matchup_length_weight: float = Field(0.26, ge=0.0, le=1.0)
    foul_protect_weight: float = Field(2.60, ge=0.0, le=6.0)
    same_pos_weight: float = Field(0.50, ge=0.0, le=2.0)
    gatorade_sensitivity: float = Field(1.00, ge=0.25, le=2.0)
    rim_guardrail_penalty: float = Field(2.50, ge=0.0, le=6.0)
    spacing_guardrail_penalty: float = Field(1.25, ge=0.0, le=4.0)


class TeamsSeasonsResponse(BaseModel):
    seasons: list[str]
    teamsBySeason: dict[str, list[str]]
    defaultWeights: SubstitutionWeightsSchema
    philosophyPresets: dict[str, SubstitutionWeightsSchema]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    modelsLoaded: bool
    parquetCount: int
    reportsLoaded: int
    clutchPossessionsCount: int
    h2hPairsCount: int
