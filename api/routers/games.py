"""Live scoreboard slate and Quarter/Clock game-state replay endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query

from api.deps import EngineRegistry, get_engines
from api.schemas.live import LiveGameStateResponse, SlateResponse
from api.services.live_service import get_live_game_state_cached, get_live_slate_cached

router = APIRouter(prefix="/api/games", tags=["games"])


@router.get("/slate", response_model=SlateResponse)
async def live_slate(
    force_refresh: bool = Query(False),
    reg: EngineRegistry = Depends(get_engines),
) -> SlateResponse:
    payload = await get_live_slate_cached(reg, force_refresh=force_refresh)
    return SlateResponse(**payload)


@router.get("/{game_id}/state", response_model=LiveGameStateResponse)
async def live_game_state(
    game_id: str,
    period: int | None = Query(None, ge=1, le=10),
    clock_sec: float | None = Query(None, ge=0.0, le=720.0),
    replay_fraction: float | None = Query(None, ge=0.0, le=1.0),
    force_refresh: bool = Query(False),
    reg: EngineRegistry = Depends(get_engines),
) -> LiveGameStateResponse:
    if period is not None and clock_sec is not None:
        max_sec = 300.0 if period >= 5 else 720.0
        if clock_sec > max_sec:
            raise HTTPException(
                status_code=422,
                detail=f"clock_sec ({clock_sec}) cannot exceed {max_sec}s for period {period}",
            )
    state = await get_live_game_state_cached(
        reg,
        game_id=game_id,
        period=period,
        clock_sec=clock_sec,
        replay_fraction=replay_fraction,
        force_refresh=force_refresh,
    )
    return LiveGameStateResponse(**state)
