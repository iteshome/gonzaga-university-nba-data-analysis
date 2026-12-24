"""Opponent late-game vulnerability & star-resting rotation timeline endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query

from api.deps import EngineRegistry, get_engines
from api.schemas.scouting import (
    OpponentRotationsResponse,
    StarRestAlertResponse,
    TeamVulnerabilityResponse,
)
from api.serializers import df_to_records, sanitize_for_json
from src.opponent_scouting import (
    check_upcoming_star_rest_window,
    get_opponent_rotation_windows,
    get_team_vulnerability_card,
)

router = APIRouter(prefix="/api/scouting", tags=["scouting"])


@router.get("/{team_tricode}/vulnerability", response_model=TeamVulnerabilityResponse)
def team_vulnerability_route(
    team_tricode: str,
    season_year: str | None = Query(None),
    include_league: bool = Query(True),
    reg: EngineRegistry = Depends(get_engines),
) -> TeamVulnerabilityResponse:
    try:
        card = get_team_vulnerability_card(reg.vuln_df, team_tricode, season_year=season_year)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND", "message": str(exc)}) from exc

    league_comp = []
    if include_league:
        season_used = card["seasonUsed"]
        sub = reg.vuln_df[reg.vuln_df["seasonYear"] == season_used].sort_values("vulnerabilityScore", ascending=True)
        league_comp = df_to_records(
            sub[
                [
                    "teamTricode",
                    "vulnerabilityScore",
                    "vulnerabilityTier",
                    "lateTovRate",
                    "oppLate3pPctAllowed",
                    "oppLateRimPctAllowed",
                    "lateFtPct",
                    "shrunkLeadBlownRate",
                    "primaryAttackTactic",
                ]
            ]
        )

    payload = sanitize_for_json(card)
    payload["leagueComparison"] = league_comp
    return TeamVulnerabilityResponse(**payload)


@router.get("/{team_tricode}/rotations", response_model=OpponentRotationsResponse)
def opponent_rotations_route(
    team_tricode: str,
    season_year: str | None = Query(None),
    reg: EngineRegistry = Depends(get_engines),
) -> OpponentRotationsResponse:
    try:
        rot = get_opponent_rotation_windows(reg.rot_df, team_tricode, season_year=season_year)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND", "message": str(exc)}) from exc
    return OpponentRotationsResponse(**sanitize_for_json(rot))


@router.get("/{team_tricode}/star-rest-alert", response_model=StarRestAlertResponse)
def star_rest_alert_route(
    team_tricode: str,
    period: int = Query(1, ge=1, le=10),
    clock_sec: float = Query(480.0, ge=0.0, le=720.0),
    lookahead_sec: float = Query(120.0, ge=0.0, le=720.0),
    season_year: str | None = Query(None),
    reg: EngineRegistry = Depends(get_engines),
) -> StarRestAlertResponse:
    max_sec = 300.0 if period >= 5 else 720.0
    if clock_sec > max_sec:
        raise HTTPException(
            status_code=422,
            detail=f"clock_sec ({clock_sec}) cannot exceed {max_sec}s for period {period}",
        )
    try:
        alert = check_upcoming_star_rest_window(
            reg.rot_df,
            team_tricode,
            period=period,
            clock_sec=clock_sec,
            lookahead_sec=lookahead_sec,
            season_year=season_year,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND", "message": str(exc)}) from exc
    return StarRestAlertResponse(**sanitize_for_json(alert))
