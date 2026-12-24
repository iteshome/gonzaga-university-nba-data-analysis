"""Coach Sideline composite bundle, substitutions, lineup guardrails, and alerts routers."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from api.deps import EngineRegistry, get_engines
from api.schemas.bundle import CoachBundleRequest, CoachSidelineBundleResponse
from api.schemas.coaching import (
    AttackAlertsRequest,
    AttackAlertsResponse,
    LineupGuardrailsRequest,
    LineupGuardrailsResponse,
    SubstitutionRecommendRequest,
    SubstitutionRecommendResponse,
    TimeoutTriggerRequest,
    TimeoutTriggerResponse,
)
from api.serializers import sanitize_for_json
from api.services.coach_bundle import build_coach_sideline_bundle, run_guarded_substitutions
from src.lineup_guardrails import (
    detect_live_attack_alerts,
    evaluate_lineup_guardrails,
    evaluate_timeout_trigger,
)
from src.substitution_engine import SubstitutionWeights

router = APIRouter(prefix="/api", tags=["coach"])


@router.post("/coach/sideline-bundle", response_model=CoachSidelineBundleResponse)
async def coach_sideline_bundle(
    req: CoachBundleRequest,
    reg: EngineRegistry = Depends(get_engines),
) -> CoachSidelineBundleResponse:
    payload = await build_coach_sideline_bundle(reg, req)
    return CoachSidelineBundleResponse(**payload)


@router.post("/substitutions/recommend", response_model=SubstitutionRecommendResponse)
def recommend_substitutions_route(
    req: SubstitutionRecommendRequest,
    reg: EngineRegistry = Depends(get_engines),
) -> SubstitutionRecommendResponse:
    weights_dc = SubstitutionWeights(**req.weights.model_dump())
    fatigue_dict = {k: v.model_dump() for k, v in req.playerFatigueState.items()}
    res = run_guarded_substitutions(
        reg=reg,
        season_year=req.seasonYear,
        own_team=req.ownTeam,
        opp_team=req.oppTeam,
        own_on_ids=req.ownOnIds,
        opp_on_ids=req.oppOnIds,
        fatigue_state=fatigue_dict,
        recent_opp_sub_in_id=req.recentOppSubInId,
        game_period=req.gamePeriod,
        clock_sec=req.clockSec,
        score_margin=req.scoreMargin,
        active_own_ids=req.activeOwnIds,
        active_opp_ids=req.activeOppIds,
        fouls_map=req.foulsMap,
        weights=weights_dc,
        include_all_swaps=req.includeAllSwaps,
    )
    return SubstitutionRecommendResponse(**res)


@router.post("/guardrails/evaluate", response_model=LineupGuardrailsResponse)
def evaluate_guardrails_route(
    req: LineupGuardrailsRequest,
    reg: EngineRegistry = Depends(get_engines),
) -> LineupGuardrailsResponse:
    sub = reg.profiles_df[
        (reg.profiles_df["seasonYear"] == req.seasonYear)
        & (reg.profiles_df["playerId"].isin(req.playerIds))
    ]
    if sub.empty:
        sub = reg.profiles_df[reg.profiles_df["playerId"].isin(req.playerIds)].drop_duplicates("playerId", keep="last")
    if sub.empty:
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND", "message": "No matching playerIds found."})
    res = evaluate_lineup_guardrails(
        sub,
        rim_penalty=req.rimPenalty,
        spacing_penalty_per_shortfall=req.spacingPenaltyPerShortfall,
        min_rim_protectors=req.minRimProtectors,
        min_shooters=req.minShooters,
    )
    return LineupGuardrailsResponse(**sanitize_for_json(res))


@router.post("/guardrails/timeout-trigger", response_model=TimeoutTriggerResponse)
def timeout_trigger_route(
    req: TimeoutTriggerRequest,
    reg: EngineRegistry = Depends(get_engines),
) -> TimeoutTriggerResponse:
    int_fat = {int(k): v.model_dump() for k, v in req.fatigueState.items()}
    res = evaluate_timeout_trigger(
        own_on_ids=req.ownOnIds,
        fatigue_state=int_fat,
        opp_scoring_run=req.oppScoringRun,
        margin=req.margin,
        period=req.period,
        clock_sec=req.clockSec,
        timeouts_remaining=req.timeoutsRemaining,
        profiles_df=reg.profiles_df,
    )
    return TimeoutTriggerResponse(**sanitize_for_json(res))


@router.post("/guardrails/attack-alerts", response_model=AttackAlertsResponse)
def attack_alerts_route(
    req: AttackAlertsRequest,
    reg: EngineRegistry = Depends(get_engines),
) -> AttackAlertsResponse:
    alerts = detect_live_attack_alerts(
        own_on_ids=req.ownOnIds,
        opp_on_ids=req.oppOnIds,
        profiles_df=reg.profiles_df,
        h2h_defender_cards_df=reg.h2h_def_cards,
        threshold_height_in=req.thresholdHeightIn,
        min_games=req.minGames,
        own_bench_ids=req.ownBenchIds,
        season_year=req.seasonYear,
        min_taller_fga=req.minTallerFga,
        max_alerts=req.maxAlerts,
    )
    return AttackAlertsResponse(alerts=sanitize_for_json(alerts))
