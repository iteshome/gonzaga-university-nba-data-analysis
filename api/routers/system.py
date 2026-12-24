"""System health and global teams/seasons/weights metadata endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from api.deps import EngineRegistry, get_engines
from api.schemas.common import HealthResponse, SubstitutionWeightsSchema, TeamsSeasonsResponse

router = APIRouter(prefix="/api", tags=["system"])

PHILOSOPHY_PRESETS: dict[str, SubstitutionWeightsSchema] = {
    "Data-Calibrated Optimal (Default)": SubstitutionWeightsSchema(
        talent_weight=0.77,
        star_attack_weight=1.47,
        fatigue_weight=1.00,
        matchup_length_weight=0.26,
        foul_protect_weight=2.60,
        same_pos_weight=0.50,
        gatorade_sensitivity=1.00,
        rim_guardrail_penalty=2.50,
        spacing_guardrail_penalty=1.25,
    ),
    "Fatigue & Tempo Heavy": SubstitutionWeightsSchema(
        talent_weight=0.65,
        star_attack_weight=1.20,
        fatigue_weight=1.65,
        matchup_length_weight=0.20,
        foul_protect_weight=2.60,
        same_pos_weight=0.50,
        gatorade_sensitivity=1.25,
        rim_guardrail_penalty=2.50,
        spacing_guardrail_penalty=1.25,
    ),
    "Length & Switch Defense": SubstitutionWeightsSchema(
        talent_weight=0.70,
        star_attack_weight=1.20,
        fatigue_weight=1.00,
        matchup_length_weight=0.55,
        foul_protect_weight=2.60,
        same_pos_weight=0.50,
        gatorade_sensitivity=1.00,
        rim_guardrail_penalty=2.50,
        spacing_guardrail_penalty=1.25,
    ),
    "Star-Hunting Offense": SubstitutionWeightsSchema(
        talent_weight=0.90,
        star_attack_weight=2.40,
        fatigue_weight=0.85,
        matchup_length_weight=0.22,
        foul_protect_weight=2.20,
        same_pos_weight=0.50,
        gatorade_sensitivity=0.90,
        rim_guardrail_penalty=2.50,
        spacing_guardrail_penalty=1.25,
    ),
}


@router.get("/health", response_model=HealthResponse)
def health(reg: EngineRegistry = Depends(get_engines)) -> HealthResponse:
    return HealthResponse(
        status="ok",
        modelsLoaded=True,
        parquetCount=13,
        reportsLoaded=4,
        clutchPossessionsCount=int(len(reg.rec.df)),
        h2hPairsCount=int(len(reg.h2h_pairs)),
    )


@router.get("/meta/teams-seasons", response_model=TeamsSeasonsResponse)
def teams_seasons(reg: EngineRegistry = Depends(get_engines)) -> TeamsSeasonsResponse:
    seasons = sorted(reg.profiles_df["seasonYear"].dropna().astype(str).unique().tolist(), reverse=True)
    teams_by_season: dict[str, list[str]] = {}
    for s in seasons:
        teams = sorted(
            reg.profiles_df[reg.profiles_df["seasonYear"] == s]["teamTricode"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )
        teams_by_season[s] = teams
    return TeamsSeasonsResponse(
        seasons=seasons,
        teamsBySeason=teams_by_season,
        defaultWeights=SubstitutionWeightsSchema(),
        philosophyPresets=PHILOSOPHY_PRESETS,
    )
