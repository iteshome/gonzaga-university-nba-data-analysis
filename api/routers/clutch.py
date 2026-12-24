"""End-game pace strategies, trailing intentional foul, Foul-Up-3, and clutch FT endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from api.deps import EngineRegistry, get_engines
from api.schemas.clutch import (
    EndGameStrategyRequest,
    EndGameStrategyResponse,
    FoulTargetsRequest,
    FoulTargetsResponse,
    FoulUp3Request,
    FoulUp3Response,
    TrailingFoulRequest,
    TrailingFoulResponse,
)
from api.serializers import sanitize_for_json
from src.clutch_foul_engine import (
    evaluate_foul_up_3,
    evaluate_trailing_foul_strategy,
    rank_foul_targets_and_inbounders,
)

router = APIRouter(prefix="/api/clutch", tags=["clutch"])


@router.post("/strategies", response_model=EndGameStrategyResponse)
def clutch_strategies_route(
    req: EndGameStrategyRequest,
    reg: EngineRegistry = Depends(get_engines),
) -> EndGameStrategyResponse:
    res = reg.rec.evaluate_strategies(
        start_clock=req.startClock,
        margin_off=req.marginOff,
        is_ot=req.isOt,
        is_home_off=req.isHomeOff,
        is_playoff=req.isPlayoff,
        def_in_bonus=req.defInBonus,
        off_timeouts_used=req.offTimeoutsUsed,
        def_timeouts_used=req.defTimeoutsUsed,
        off_pre_ortg=req.offPreOrtg,
        def_pre_ortg=req.defPreOrtg,
        off_pre_sec=req.offPreSec,
        def_pre_sec=req.defPreSec,
        top_k=req.topK,
        exclude_game_id=req.excludeGameId,
        prior_w=req.priorW,
        three_pt_mult=req.threePtMult,
        rim_ft_mult=req.rimFtMult,
        tov_mult=req.tovMult,
    )
    return EndGameStrategyResponse(**sanitize_for_json(res))


@router.post("/trailing-foul", response_model=TrailingFoulResponse)
def trailing_foul_route(
    req: TrailingFoulRequest,
    reg: EngineRegistry = Depends(get_engines),
) -> TrailingFoulResponse:
    res = evaluate_trailing_foul_strategy(
        recommender=reg.rec,
        seconds_remaining=req.secondsRemaining,
        margin=req.margin,
        opp_in_bonus=req.oppInBonus,
        timeouts_left=req.timeoutsLeft,
        opp_timeouts_left=req.oppTimeoutsLeft,
        opp_on_ft_pct=req.oppOnFtPct,
        own_off_rating=req.ownOffRating,
        opp_off_rating=req.oppOffRating,
        is_home_trailing=req.isHomeTrailing,
        is_ot=req.isOt,
        is_playoff=req.isPlayoff,
        include_boundary_analysis=req.includeBoundaryAnalysis,
    )
    return TrailingFoulResponse(**sanitize_for_json(res))


@router.post("/foul-up-3", response_model=FoulUp3Response)
def foul_up_3_route(
    req: FoulUp3Request,
    reg: EngineRegistry = Depends(get_engines),
) -> FoulUp3Response:
    res = evaluate_foul_up_3(
        recommender=reg.rec,
        seconds_remaining=req.secondsRemaining,
        opp_ft_pct=req.oppFtPct,
        opp_3p_pct=req.opp3pPct,
        opp_2p_pct=req.opp2pPct,
        own_ft_pct=req.ownFtPct,
        opp_timeouts_left=req.oppTimeoutsLeft,
        own_timeouts_left=req.ownTimeoutsLeft,
        is_home_leading=req.isHomeLeading,
        is_ot=req.isOt,
        is_playoff=req.isPlayoff,
    )
    return FoulUp3Response(**sanitize_for_json(res))


@router.post("/foul-targets", response_model=FoulTargetsResponse)
def foul_targets_route(
    req: FoulTargetsRequest,
    reg: EngineRegistry = Depends(get_engines),
) -> FoulTargetsResponse:
    res = rank_foul_targets_and_inbounders(
        reg.clutch_ft_df,
        opp_on_ids=req.oppOnIds,
        own_bench_ids=req.ownBenchIds,
        season_year=req.seasonYear,
        own_on_ids=req.ownOnIds,
        top_n=req.topN,
    )
    return FoulTargetsResponse(**sanitize_for_json(res))
