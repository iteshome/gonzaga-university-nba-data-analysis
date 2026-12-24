"""Model Lab endpoints for judge empirical proofs, H2H tracking, and local WP replay."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query

from api.deps import EngineRegistry, get_engines
from api.routers.coach_helpers import format_lab_clock
from api.schemas.lab import (
    FatiguePlayerOption,
    H2HPairsResponse,
    PlayerFatigueDetailResponse,
    WpReplayResponse,
)
from api.serializers import df_to_records, sanitize_for_json

router = APIRouter(prefix="/api/lab", tags=["lab"])


@router.get("/fatigue/players", response_model=list[FatiguePlayerOption])
def lab_fatigue_players(reg: EngineRegistry = Depends(get_engines)) -> list[FatiguePlayerOption]:
    df = reg.p_fat_sum[["playerId", "playerName", "teamTricode", "fatigueOutlierType", "totalFGA"]].copy()
    return [FatiguePlayerOption(**row) for row in df_to_records(df)]


@router.get("/fatigue/{player_id}", response_model=PlayerFatigueDetailResponse)
def lab_fatigue_detail(
    player_id: int,
    curve_type: Literal["continuous_min", "cumulative_min", "gatorade_tier"] = Query("continuous_min"),
    outlier_type: str = Query("ALL"),
    reg: EngineRegistry = Depends(get_engines),
) -> PlayerFatigueDetailResponse:
    p_rows = reg.p_fat_sum[reg.p_fat_sum["playerId"] == player_id]
    if p_rows.empty:
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND", "message": f"Player {player_id} not found."})

    p_sum = sanitize_for_json(p_rows.iloc[0].to_dict())
    pc_sub = reg.p_fat_curves[(reg.p_fat_curves["playerId"] == player_id) & (reg.p_fat_curves["curveType"] == curve_type)]

    qual_pool = reg.p_fat_sum[reg.p_fat_sum["qualifiedOutlierPool"] == True].copy()
    if outlier_type and outlier_type not in ("ALL", "All Qualified (≥450 FGA)"):
        qual_pool = qual_pool[qual_pool["fatigueOutlierType"] == outlier_type]
    sort_asc = "Heavy-Fade" in outlier_type
    qual_pool = qual_pool.sort_values("shrunkTiredVsFreshEFG", ascending=sort_asc).head(25)

    return PlayerFatigueDetailResponse(
        playerSummary=p_sum,
        curvePoints=df_to_records(pc_sub),
        outlierPool=df_to_records(qual_pool),
    )


@router.get("/h2h/summary")
def lab_h2h_summary(reg: EngineRegistry = Depends(get_engines)) -> dict[str, Any]:
    return sanitize_for_json(
        {
            "findings": reg.h2h_findings,
            "defenderNames": reg.h2h_def_names,
            "offenderNames": reg.h2h_off_names,
        }
    )


@router.get("/h2h/pairs", response_model=H2HPairsResponse)
def lab_h2h_pairs(
    mode: Literal["defender", "offender"] = Query("defender"),
    player_name: str = Query(...),
    min_poss: int = Query(35, ge=5, le=300),
    limit: int = Query(25, ge=1, le=100),
    reg: EngineRegistry = Depends(get_engines),
) -> H2HPairsResponse:
    col = "def_playerName" if mode == "defender" else "off_playerName"
    sort_col = "partialPoss" if mode == "defender" else "ptsPer100Poss"
    sub = reg.h2h_pairs[(reg.h2h_pairs[col] == player_name) & (reg.h2h_pairs["partialPoss"] >= min_poss)].copy()
    total = int(len(sub))
    sub = sub.sort_values(sort_col, ascending=False).head(limit)
    return H2HPairsResponse(
        mode=mode,
        playerName=player_name,
        minPoss=min_poss,
        totalMatchingPairs=total,
        items=df_to_records(sub),
    )


@router.get("/mismatches")
def lab_mismatches(
    season_year: str = Query("2026-27"),
    own_team: str = Query("OKC"),
    opp_team: str = Query("BOS"),
    min_style_sim: float = Query(0.55, ge=0.1, le=0.95),
    min_height_adv: float = Query(1.5, ge=0.0, le=10.0),
    max_speed_loss: float = Query(0.06, ge=-1.0, le=2.0),
    reg: EngineRegistry = Depends(get_engines),
) -> list[dict[str, Any]]:
    df = reg.advisor.find_physical_mismatch_targets(
        season_year=season_year,
        own_team=own_team,
        opp_team=opp_team,
        min_style_sim=min_style_sim,
        min_height_adv=min_height_adv,
        max_speed_loss=max_speed_loss,
    )
    return df_to_records(df)


@router.get("/hydration-star-proof")
def lab_hydration_star_proof(
    role_players_only: bool = Query(True),
    limit: int = Query(25, ge=5, le=100),
    reg: EngineRegistry = Depends(get_engines),
) -> dict[str, Any]:
    so = reg.star_off_df[~reg.star_off_df["isStar"]] if role_players_only else reg.star_off_df
    return sanitize_for_json(
        {
            "gatoradeValidation": reg.gat_val.get("gatorade_tier_validation", []),
            "starRestingMatrix": reg.sub_bt.get("star_resting_matrix", []),
            "physicalMismatchStints": reg.sub_bt.get("physical_mismatch_stints", []),
            "starOffLeaderboard": df_to_records(so.head(limit)),
        }
    )


@router.get("/comeback-landscape")
def lab_comeback_landscape(reg: EngineRegistry = Depends(get_engines)) -> dict[str, Any]:
    return sanitize_for_json(
        {
            "comebackRatesFrom5m": reg.eval_summary.get("comeback_rates_from_5m", []),
            "rolePaceSummary": reg.eval_summary.get("role_pace_summary", []),
        }
    )


@router.get("/wp-replay/games")
def lab_wp_replay_games(reg: EngineRegistry = Depends(get_engines)) -> dict[str, Any]:
    return sanitize_for_json(
        {
            "games": df_to_records(reg.live_2026_27_meta),
            "subsetMetrics": reg.eval_summary.get("subset_metrics", {}),
        }
    )


@router.get("/wp-replay/{game_id}", response_model=WpReplayResponse)
def lab_wp_replay_detail(
    game_id: str,
    reg: EngineRegistry = Depends(get_engines),
) -> WpReplayResponse:
    gid = str(game_id).zfill(10)
    meta_rows = reg.live_2026_27_meta[reg.live_2026_27_meta["gameId"].astype(str).str.zfill(10) == gid]
    if meta_rows.empty:
        meta_rows = reg.meta_df[reg.meta_df["gameId"].astype(str).str.zfill(10) == gid]
    if meta_rows.empty:
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND", "message": f"Game {gid} not found."})

    mr = meta_rows.iloc[0]
    g_df = reg.rec.df[(reg.rec.df["gameId"].astype(str).str.zfill(10) == gid) & (reg.rec.df["period"] == 4)].copy()
    if g_df.empty:
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND", "message": f"No Q4 clutch possessions for {gid}."})

    g_df = reg.rec._attach_post_possession_wp(g_df)
    g_df["homeWP"] = np.where(g_df["isHomeOff"] == 1, g_df["predOffWP"], 1.0 - g_df["predOffWP"])
    g_df["clockFormatted"] = g_df["startClock"].map(format_lab_clock)

    cols = [
        "period",
        "startClock",
        "clockFormatted",
        "offTricode",
        "defTricode",
        "marginOffStart",
        "possSeconds",
        "outcome",
        "predOffWP",
        "homeWP",
        "wpAfterOff",
        "wpDeltaOff",
    ]
    traj = df_to_records(g_df[[c for c in cols if c in g_df.columns]])
    return WpReplayResponse(
        gameId=gid,
        homeTricode=str(mr["homeTricode"]),
        awayTricode=str(mr["awayTricode"]),
        gameDate=str(mr["gameDate"]),
        finalScoreHome=int(mr["finalScoreHome"]),
        finalScoreAway=int(mr["finalScoreAway"]),
        trajectory=traj,
    )
