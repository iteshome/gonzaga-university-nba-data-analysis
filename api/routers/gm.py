"""GM Front Office War Room endpoints: Roster Stress Test, Trade Fit, Specialist Finder & Player Pool."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query

from api.deps import EngineRegistry, get_engines
from api.schemas.gm import (
    GmRosterAuditResponse,
    GmSpecialistsResponse,
    GmSwapRequest,
    GmSwapSimulationResponse,
)
from api.serializers import df_to_records, safe_height_label, sanitize_for_json
from src.gm_engine import audit_team_roster, find_gm_specialists, simulate_roster_swap
from src.substitution_engine import format_height

router = APIRouter(prefix="/api/gm", tags=["gm"])


def _enrich_gm_height(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for r in rows:
        r["heightFormatted"] = safe_height_label(r.get("heightInches"), format_height)
    return rows


def _audit_summary(audit: dict[str, Any]) -> dict[str, Any]:
    return sanitize_for_json(
        {
            "totalCombos": audit["totalCombos"],
            "viableBalancedCount": audit["viableBalancedCount"],
            "rimProtectorCount": audit["rimProtectorCount"],
            "shooterCount": audit["shooterCount"],
            "ftLiabilityCount": audit["ftLiabilityCount"],
            "nonStarNetRatingGap": audit["nonStarNetRatingGap"],
            "bestOverallClosing": audit["bestOverallClosing"],
            "bestBalancedClosing": audit["bestBalancedClosing"],
        }
    )


@router.get("/roster-audit", response_model=GmRosterAuditResponse)
def gm_roster_audit_route(
    team_tricode: str = Query(...),
    season_year: str = Query("2026-27"),
    top_n_rotation: int = Query(9, ge=7, le=10),
    reg: EngineRegistry = Depends(get_engines),
) -> GmRosterAuditResponse:
    audit = audit_team_roster(
        team_tricode=team_tricode,
        season_year=season_year,
        profiles_df=reg.profiles_df,
        clutch_ft_df=reg.clutch_ft_df,
        resilience_df=reg.resilience_df,
        h2h_def_cards_df=reg.h2h_def_cards,
        vuln_df=reg.vuln_df,
        rot_df=reg.rot_df,
        top_n_rotation=top_n_rotation,
    )
    if audit["rosterAuditDf"].empty:
        raise HTTPException(
            status_code=404,
            detail={"code": "ENTITY_NOT_FOUND", "message": f"No players found for {team_tricode} in {season_year}."},
        )

    payload = sanitize_for_json(audit)
    payload["rosterAuditDf"] = _enrich_gm_height(payload["rosterAuditDf"])
    payload["huntedPlayersDf"] = _enrich_gm_height(payload["huntedPlayersDf"])
    return GmRosterAuditResponse(**payload)


@router.post("/simulate-swap", response_model=GmSwapSimulationResponse)
def gm_simulate_swap_route(
    req: GmSwapRequest,
    reg: EngineRegistry = Depends(get_engines),
) -> GmSwapSimulationResponse:
    try:
        sim = simulate_roster_swap(
            own_team=req.ownTeam,
            out_player_id=req.outPlayerId,
            in_player_id=req.inPlayerId,
            season_year=req.seasonYear,
            profiles_df=reg.profiles_df,
            clutch_ft_df=reg.clutch_ft_df,
            resilience_df=reg.resilience_df,
            h2h_def_cards_df=reg.h2h_def_cards,
            h2h_off_cards_df=reg.h2h_off_cards,
            vuln_df=reg.vuln_df,
            rot_df=reg.rot_df,
            rival_teams=req.rivalTeams,
            top_n_rotation=req.topNRotation,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND", "message": str(exc)}) from exc

    before_sum = _audit_summary(sim["beforeAudit"])
    after_sum = _audit_summary(sim["afterAudit"])
    out_p = sanitize_for_json(sim["outPlayer"])
    in_p = sanitize_for_json(sim["inPlayer"])
    out_p["heightFormatted"] = safe_height_label(out_p.get("heightInches"), format_height)
    in_p["heightFormatted"] = safe_height_label(in_p.get("heightInches"), format_height)

    return GmSwapSimulationResponse(
        ownTeam=sim["ownTeam"],
        seasonYear=sim["seasonYear"],
        outPlayer=out_p,
        inPlayer=in_p,
        closingScoreDelta=float(sim["closingScoreDelta"]),
        viableBalancedDelta=int(sim["viableBalancedDelta"]),
        netRtgDelta=float(sim["netRtgDelta"]),
        resilienceDelta=float(sim["resilienceDelta"]),
        clutchFtDelta=float(sim["clutchFtDelta"]),
        guardrailRepaired=bool(sim["guardrailRepaired"]),
        beforeSummary=before_sum,
        afterSummary=after_sum,
        contenderFitDf=df_to_records(sim["contenderFitDf"]),
    )


@router.get("/specialists", response_model=GmSpecialistsResponse)
def gm_specialists_route(
    season_year: str = Query("2026-27"),
    category: Literal["ALL", "STAMINA_WORKHORSES", "LENGTH_OUTLIERS", "CLOSING_3D_FT"] = Query("ALL"),
    exclude_team: str | None = Query(None),
    min_mpg: float = Query(12.0, ge=0.0, le=40.0),
    max_mpg: float = Query(34.0, ge=5.0, le=48.0),
    top_n: int = Query(25, ge=5, le=60),
    reg: EngineRegistry = Depends(get_engines),
) -> GmSpecialistsResponse:
    df = find_gm_specialists(
        season_year=season_year,
        profiles_df=reg.profiles_df,
        clutch_ft_df=reg.clutch_ft_df,
        resilience_df=reg.resilience_df,
        h2h_def_cards_df=reg.h2h_def_cards,
        h2h_off_cards_df=reg.h2h_off_cards,
        category=category,
        exclude_team=exclude_team,
        min_mpg=min_mpg,
        max_mpg=max_mpg,
        top_n=top_n,
    )
    items = _enrich_gm_height(df_to_records(df))
    return GmSpecialistsResponse(seasonYear=season_year, category=category, items=items)


@router.get("/player-pool")
def gm_player_pool_route(
    season_year: str = Query("2026-27"),
    team_tricode: str | None = Query(None),
    exclude_team: str | None = Query(None),
    rotation_only: bool = Query(False),
    min_mpg: float = Query(0.0, ge=0.0, le=40.0),
    reg: EngineRegistry = Depends(get_engines),
) -> list[dict[str, Any]]:
    sub = reg.profiles_df[reg.profiles_df["seasonYear"] == season_year].copy()
    if team_tricode:
        sub = sub[sub["teamTricode"] == team_tricode]
    if exclude_team:
        sub = sub[sub["teamTricode"] != exclude_team]
    if rotation_only:
        rot = sub[sub["isRotation"] == True]
        if len(rot) >= 5 or not team_tricode:
            sub = rot
    if min_mpg > 0:
        sub = sub[sub["minPerGame"] >= min_mpg]

    sub = sub.sort_values(["minPerGame", "shrunkNetRating"], ascending=[False, False])
    cols = [
        "playerId",
        "playerName",
        "teamTricode",
        "archetype",
        "isStar",
        "isRotation",
        "minPerGame",
        "shrunkNetRating",
        "heightInches",
        "wingspanInches",
        "avgSpeed",
        "fg3aShare",
        "blkPer36",
    ]
    rows = df_to_records(sub[[c for c in cols if c in sub.columns]])
    return _enrich_gm_height(rows)
