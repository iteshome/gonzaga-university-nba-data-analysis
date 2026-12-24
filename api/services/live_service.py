"""Thread-safe, TTL-cached live/replay NBA game state service with V3 PBP fallback."""

from __future__ import annotations

import re
import time
from typing import Any

import anyio
import numpy as np
import pandas as pd
from fastapi import HTTPException
from nba_api.live.nba.endpoints import boxscore, playbyplay

from api.deps import EngineRegistry
from api.serializers import sanitize_for_json
from src.data_loader import _infer_possession_from_events, _normalize_pbpv3_action, parse_clock_seconds
from src.live_game_connector import (
    _elapsed_game_sec,
    _parse_clk,
    _replay_live_pbp_state,
    _resolve_target_action_idx,
    fetch_live_slate,
)

_SUB_DESC_RE = re.compile(r"SUB:\s*(.+?)\s+FOR\s+(.+)$", re.IGNORECASE)


def format_clock_str(sec: float) -> str:
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m}:{s:04.1f}" if sec < 60 else f"{m}:{int(round(s)):02d}"


def _build_name_pid_lookup(game_pbp: pd.DataFrame, all_pbp: pd.DataFrame, profiles_df: pd.DataFrame) -> dict[tuple[int, str], int]:
    """Build priority-ordered (teamId, normalized_name) -> personId lookup for V3 substitution parsing."""
    lookup: dict[tuple[int, str], int] = {}

    def _register(tid: int, pid: int, raw_name: str) -> None:
        if pid <= 0 or tid <= 0 or not raw_name:
            return
        k = raw_name.strip().lower()
        lookup.setdefault((tid, k), pid)
        if "." in k:
            # Handle "J. Doe" or "Portis Jr." suffix
            parts = k.split()
            if len(parts) > 1:
                lookup.setdefault((tid, " ".join(parts[1:])), pid)

    # 1. Highest priority: players directly present in this game's PBP rows
    for df_src in (game_pbp, all_pbp):
        if df_src is None or df_src.empty:
            continue
        for _, r in df_src[["teamId", "personId", "playerName", "playerNameI"]].drop_duplicates().iterrows():
            tid = int(r.get("teamId") or 0)
            pid = int(r.get("personId") or 0)
            _register(tid, pid, str(r.get("playerName") or ""))
            _register(tid, pid, str(r.get("playerNameI") or ""))

    # 2. Fallback: 2026-27 player profiles scoped by teamId
    if profiles_df is not None and not profiles_df.empty:
        prof_26 = profiles_df[profiles_df["seasonYear"] == "2026-27"]
        if prof_26.empty:
            prof_26 = profiles_df
        for _, r in prof_26[["teamId", "playerId", "playerName"]].drop_duplicates().iterrows():
            tid = int(r.get("teamId") or 0)
            pid = int(r.get("playerId") or 0)
            full_name = str(r.get("playerName") or "").strip()
            if full_name:
                _register(tid, pid, full_name)
                parts = full_name.split()
                if len(parts) >= 2:
                    _register(tid, pid, " ".join(parts[1:]))
                    _register(tid, pid, parts[-1])

    return lookup


def _normalize_v3_pbp_to_cdn_actions(
    raw_pbp: pd.DataFrame,
    game_id: str,
    game_meta_row: dict[str, Any],
    profiles_df: pd.DataFrame,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Convert PlayByPlayV3 parquet rows for one game into cdnnba action dicts + synthetic BoxScore metadata."""
    gid = str(game_id).zfill(10)
    g_df = raw_pbp[raw_pbp["gameId"].astype(str).str.zfill(10) == gid].copy()
    if g_df.empty:
        return [], {}

    g_df = g_df.sort_values(["period", "actionNumber", "actionId"]).reset_index(drop=True)
    g_df["gameId"] = gid
    g_df["orderNumber"] = pd.to_numeric(g_df["actionNumber"], errors="coerce").fillna(0).astype("int64") * 10000

    sh = pd.to_numeric(g_df["scoreHome"], errors="coerce")
    sa = pd.to_numeric(g_df["scoreAway"], errors="coerce")
    if pd.isna(sh.iloc[0]):
        sh.iloc[0] = 0
    if pd.isna(sa.iloc[0]):
        sa.iloc[0] = 0
    g_df["scoreHome"] = sh.ffill().fillna(0).astype(int)
    g_df["scoreAway"] = sa.ffill().fillna(0).astype(int)
    g_df["teamId"] = pd.to_numeric(g_df["teamId"], errors="coerce").fillna(0).astype("int64")
    g_df["personId"] = pd.to_numeric(g_df["personId"], errors="coerce").fillna(0).astype("int64")
    g_df["shotValue"] = pd.to_numeric(g_df["shotValue"], errors="coerce").fillna(0).astype(int)
    g_df["clockSeconds"] = parse_clock_seconds(g_df["clock"])

    descs = g_df["description"].fillna("").astype(str)
    acts = g_df["actionType"].fillna("").astype(str)
    svals = g_df["shotValue"].to_numpy()
    g_df["actionType"] = [_normalize_pbpv3_action(a, int(sv), d) for a, sv, d in zip(acts, svals, descs)]

    sub = g_df["subType"].fillna("").astype(str)
    is_ft = g_df["actionType"] == "freethrow"
    g_df.loc[is_ft, "shotResult"] = np.where(descs.loc[is_ft].str.contains("MISS ", case=False), "Missed", "Made")

    is_foul = g_df["actionType"] == "foul"
    g_df["descriptor"] = ""
    g_df.loc[is_foul & sub.str.contains("Shooting", case=False), "descriptor"] = "shooting"
    g_df.loc[is_foul & sub.str.contains("Loose Ball", case=False), "descriptor"] = "loose ball"
    g_df.loc[is_foul & sub.str.contains("Take", case=False), "descriptor"] = "take"
    g_df.loc[is_foul & sub.str.contains("Offensive", case=False), "subType"] = "offensive"
    g_df.loc[is_foul & ~sub.str.contains("Offensive|Technical", case=False), "subType"] = "personal"
    g_df.loc[is_foul & sub.str.contains("Technical", case=False), "subType"] = "technical"

    is_to = g_df["actionType"] == "timeout"
    g_df.loc[is_to, "subType"] = np.where(
        sub.loc[is_to].str.contains("Regular|Full", case=False),
        "full",
        sub.loc[is_to].str.lower(),
    )

    home_id = int(game_meta_row.get("homeTeamId") or 0)
    away_id = int(game_meta_row.get("awayTeamId") or 0)
    if home_id == 0 or away_id == 0:
        h_rows = g_df[(g_df["location"] == "h") & (g_df["teamId"] != 0)]["teamId"]
        v_rows = g_df[(g_df["location"] == "v") & (g_df["teamId"] != 0)]["teamId"]
        home_id = int(h_rows.mode().iloc[0]) if not h_rows.empty else home_id
        away_id = int(v_rows.mode().iloc[0]) if not v_rows.empty else away_id

    g_df["possession"] = _infer_possession_from_events(g_df, {gid: home_id}, {gid: away_id})
    pid_lookup = _build_name_pid_lookup(g_df, raw_pbp, profiles_df)

    actions: list[dict[str, Any]] = []
    team_players: dict[int, set[int]] = {home_id: set(), away_id: set()}

    for _, r in g_df.iterrows():
        tid = int(r["teamId"])
        pid = int(r["personId"])
        act_type = str(r["actionType"])
        desc = str(r["description"] or "")
        base = {
            "period": int(r["period"]),
            "clock": str(r["clock"]),
            "orderNumber": int(r["orderNumber"]),
            "teamId": tid,
            "personId": pid,
            "actionType": act_type,
            "subType": str(r["subType"] or ""),
            "descriptor": str(r["descriptor"] or ""),
            "shotResult": str(r.get("shotResult") or ""),
            "scoreHome": int(r["scoreHome"]),
            "scoreAway": int(r["scoreAway"]),
            "possession": int(r["possession"]),
            "assistPersonId": 0,
            "description": desc,
        }
        if tid in team_players and pid > 0:
            team_players[tid].add(pid)

        if act_type == "substitution" and not base["subType"]:
            m = _SUB_DESC_RE.search(desc)
            if m and pid > 0:
                in_name = m.group(1).strip().lower()
                in_pid = pid_lookup.get((tid, in_name), 0)
                if in_pid == 0 and "." in in_name:
                    in_pid = pid_lookup.get((tid, in_name.split()[-1]), 0)
                out_act = {**base, "subType": "out", "personId": pid}
                actions.append(out_act)
                if in_pid > 0:
                    if tid in team_players:
                        team_players[tid].add(in_pid)
                    in_act = {**base, "subType": "in", "personId": in_pid, "orderNumber": base["orderNumber"] + 1}
                    actions.append(in_act)
                continue
        actions.append(base)

    max_per = int(g_df["period"].max()) if not g_df.empty else 4
    bx_meta = {
        "gameId": gid,
        "gameStatus": 3,
        "gameStatusText": f"Final ({game_meta_row.get('gameDate', '')})",
        "period": max_per,
        "gameClock": "PT00M00.00S",
        "homeTeam": {
            "teamId": home_id,
            "teamTricode": str(game_meta_row.get("homeTricode") or ""),
            "score": int(game_meta_row.get("finalScoreHome") or int(g_df["scoreHome"].max())),
            "inBonus": False,
            "players": [{"personId": p, "status": "ACTIVE", "oncourt": "0", "statistics": {"foulsPersonal": 0}} for p in sorted(team_players.get(home_id, set()))],
        },
        "awayTeam": {
            "teamId": away_id,
            "teamTricode": str(game_meta_row.get("awayTricode") or ""),
            "score": int(game_meta_row.get("finalScoreAway") or int(g_df["scoreAway"].max())),
            "inBonus": False,
            "players": [{"personId": p, "status": "ACTIVE", "oncourt": "0", "statistics": {"foulsPersonal": 0}} for p in sorted(team_players.get(away_id, set()))],
        },
    }
    return actions, bx_meta


def _extract_roster(team_dict: dict[str, Any]) -> tuple[list[int], list[int], list[dict[str, Any]], dict[int, int]]:
    active_ids, on_ids, inactive_list = [], [], []
    fouls: dict[int, int] = {}
    for p in team_dict.get("players", []):
        pid = int(p["personId"])
        if p.get("status") == "ACTIVE":
            active_ids.append(pid)
            if str(p.get("oncourt", "0")) == "1":
                on_ids.append(pid)
            fouls[pid] = int((p.get("statistics") or {}).get("foulsPersonal", 0) or 0)
        else:
            inactive_list.append(
                {"playerId": pid, "name": str(p.get("name", "")), "reason": str(p.get("notPlayingReason", "INACTIVE"))}
            )
    return active_ids, on_ids, inactive_list, fouls


def _fetch_live_raw_sync(gid: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    bx = boxscore.BoxScore(gid, timeout=12).get_dict().get("game", {})
    pbp_actions = playbyplay.PlayByPlay(gid, timeout=12).get_dict().get("game", {}).get("actions", [])
    return bx, pbp_actions


async def get_live_slate_cached(reg: EngineRegistry, force_refresh: bool = False) -> dict[str, Any]:
    """Fetch today's live/scheduled NBA games + recent 2026-27 games with 10s TTL caching."""
    cache = reg.live_cache
    if not force_refresh and "slate" in cache.slate_cache:
        return cache.slate_cache["slate"]

    async with cache.slate_lock:
        if not force_refresh and "slate" in cache.slate_cache:
            return cache.slate_cache["slate"]
        try:
            raw_items = await anyio.to_thread.run_sync(fetch_live_slate, reg.meta_df)
            has_today = any(item.get("source") == "today_scoreboard" for item in raw_items)
            items = []
            for item in raw_items:
                st_code = int(item.get("gameStatus", 3))
                raw_per = item.get("period")
                per_val = int(raw_per) if raw_per is not None else None
                def_per = per_val if (st_code == 2 and per_val is not None and per_val >= 1) else 4
                items.append({**item, "period": per_val, "defaultTargetPeriod": def_per})
            payload = {
                "items": sanitize_for_json(items),
                "degraded": not has_today,
                "liveFeedStatus": "LIVE_OK" if has_today else "FALLBACK_2026_27",
                "cachedAtIso": cache.now_iso(),
            }
            cache.slate_cache["slate"] = payload
            cache.slate_stale = payload
            return payload
        except Exception:
            if cache.slate_stale is not None:
                return {**cache.slate_stale, "degraded": True, "liveFeedStatus": "FALLBACK_2026_27"}
            # Build purely offline fallback from games_metadata.parquet
            items = []
            for _, r in reg.live_2026_27_meta.head(20).iterrows():
                gid = str(r["gameId"]).zfill(10)
                items.append(
                    {
                        "gameId": gid,
                        "gameStatus": 3,
                        "period": None,
                        "defaultTargetPeriod": 4,
                        "awayTricode": str(r["awayTricode"]),
                        "homeTricode": str(r["homeTricode"]),
                        "awayScore": int(r["finalScoreAway"]),
                        "homeScore": int(r["finalScoreHome"]),
                        "label": f"📼 Recent 2026-27 ({r['gameDate']}) | {r['awayTricode']} @ {r['homeTricode']} ({int(r['finalScoreAway'])}-{int(r['finalScoreHome'])}) [{gid}]",
                        "source": "recent_2026_27",
                    }
                )
            return {
                "items": items,
                "degraded": True,
                "liveFeedStatus": "FALLBACK_2026_27",
                "cachedAtIso": cache.now_iso(),
            }


def _replay_from_cached_raw(
    bx: dict[str, Any],
    pbp_actions: list[dict[str, Any]],
    gid: str,
    target_period: int | None,
    target_clock_sec: float | None,
    replay_fraction: float | None,
    cache_hit: bool,
) -> dict[str, Any]:
    home = bx.get("homeTeam", {})
    away = bx.get("awayTeam", {})
    home_id = int(home.get("teamId") or 0)
    away_id = int(away.get("teamId") or 0)
    status = int(bx.get("gameStatus", 1))

    h_active, h_on_live, h_inactive, h_fouls = _extract_roster(home)
    a_active, a_on_live, a_inactive, a_fouls = _extract_roster(away)

    max_idx = None
    frac = 1.0 if replay_fraction is None else float(replay_fraction)
    at_end = (target_period is None or target_clock_sec is None) and frac >= 0.999

    if target_period is not None and target_clock_sec is not None and pbp_actions:
        max_idx, at_end = _resolve_target_action_idx(pbp_actions, int(target_period), float(target_clock_sec))
        if at_end:
            max_idx = None
    elif pbp_actions and frac < 0.999:
        max_idx = max(10, int(round(len(pbp_actions) * frac)))

    replay = _replay_live_pbp_state(pbp_actions, home_id, away_id, max_action_idx=max_idx) if pbp_actions else {}
    max_per_in_game = max(
        [int(a.get("period", 1) or 1) for a in pbp_actions],
        default=max(4, int(bx.get("period") or 4)),
    )

    use_live_box = at_end and status in (2, 3) and len(h_on_live) == 5 and len(a_on_live) == 5
    if use_live_box:
        home_on_ids = h_on_live
        away_on_ids = a_on_live
        fouls_map = {**h_fouls, **a_fouls}
        period = int(bx.get("period") or replay.get("period", 1) or 1)
        clk = _parse_clk(bx.get("gameClock", "")) if status == 2 else float(replay.get("clockSec", 0.0))
        score_home = int(home.get("score") or replay.get("scoreHome", 0))
        score_away = int(away.get("score") or replay.get("scoreAway", 0))
        home_in_bonus = int(bool(home.get("inBonus")))
        away_in_bonus = int(bool(away.get("inBonus")))
    else:
        home_on_ids = replay.get("homeOnIds", h_on_live)[:5]
        away_on_ids = replay.get("awayOnIds", a_on_live)[:5]
        fouls_map = replay.get("foulsMap", {**h_fouls, **a_fouls})
        period = int(replay.get("period", bx.get("period", 1)) or 1)
        clk = float(replay.get("clockSec", _parse_clk(bx.get("gameClock", ""))))
        score_home = int(replay.get("scoreHome", home.get("score", 0) or 0))
        score_away = int(replay.get("scoreAway", away.get("score", 0) or 0))
        home_in_bonus = int(replay.get("homeInBonus", 0))
        away_in_bonus = int(replay.get("awayInBonus", 0))

    total_actions = int(replay.get("totalActions", len(pbp_actions)))
    # PRE_TIPOFF normalization rule (contract #6): never emit period < 1
    if (status == 1 and total_actions == 0) or period < 1:
        period = 1
        clk = 720.0

    # Ensure active IDs include any replayed active participants if synthetic BoxScore missed them
    if not h_active and replay:
        h_active = sorted(set(home_on_ids))
    if not a_active and replay:
        a_active = sorted(set(away_on_ids))

    is_clutch = (period == 4 and clk <= 300.0) or period >= 5
    h_to_rem = int(
        home["timeoutsRemaining"]
        if (use_live_box and home.get("timeoutsRemaining") is not None)
        else replay.get("homeTimeoutsRemaining", max(0, 7 - int(replay.get("homeTimeoutsUsed", 2))))
    )
    a_to_rem = int(
        away["timeoutsRemaining"]
        if (use_live_box and away.get("timeoutsRemaining") is not None)
        else replay.get("awayTimeoutsRemaining", max(0, 7 - int(replay.get("awayTimeoutsUsed", 2))))
    )

    state = {
        "gameId": gid,
        "gameStatus": status,
        "gameStatusText": str(bx.get("gameStatusText", "")),
        "homeTeamId": home_id,
        "awayTeamId": away_id,
        "homeTricode": str(home.get("teamTricode", "")),
        "awayTricode": str(away.get("teamTricode", "")),
        "scoreHome": score_home,
        "scoreAway": score_away,
        "period": period,
        "clockSec": round(float(clk), 1),
        "clockFormatted": format_clock_str(float(clk)),
        "maxPeriodInGame": max(4, int(max_per_in_game)),
        "elapsedGameSec": round(float(_elapsed_game_sec(period, float(clk))), 1),
        "isClutchWindow": bool(is_clutch),
        "possessionTeamId": int(replay.get("possessionTeamId", home_id)),
        "homeActiveIds": h_active,
        "awayActiveIds": a_active,
        "homeInactive": h_inactive,
        "awayInactive": a_inactive,
        "homeOnIds": home_on_ids,
        "awayOnIds": away_on_ids,
        "lastSubInHome": replay.get("lastSubInHome"),
        "lastSubInAway": replay.get("lastSubInAway"),
        "fatigueState": replay.get("fatigueState", {}),
        "foulsMap": fouls_map,
        "homeInBonus": home_in_bonus,
        "awayInBonus": away_in_bonus,
        "homeTimeoutsUsed": int(replay.get("homeTimeoutsUsed", 2)),
        "awayTimeoutsUsed": int(replay.get("awayTimeoutsUsed", 2)),
        "homeTimeoutsRemaining": h_to_rem,
        "awayTimeoutsRemaining": a_to_rem,
        "homeRecentRun": int(replay.get("homeRecentRun", 0)),
        "awayRecentRun": int(replay.get("awayRecentRun", 0)),
        "homeUnansweredRun": int(replay.get("homeUnansweredRun", 0)),
        "awayUnansweredRun": int(replay.get("awayUnansweredRun", 0)),
        "homeLast3MinPts": int(replay.get("homeLast3MinPts", 0)),
        "awayLast3MinPts": int(replay.get("awayLast3MinPts", 0)),
        "homeLast3MinNet": int(replay.get("homeLast3MinNet", 0)),
        "awayLast3MinNet": int(replay.get("awayLast3MinNet", 0)),
        "lastScoringTeamId": int(replay.get("lastScoringTeamId", 0)),
        "homePreORtg": float(replay.get("homePreORtg", 114.0)),
        "awayPreORtg": float(replay.get("awayPreORtg", 114.0)),
        "homePreSec": float(replay.get("homePreSec", 14.2)),
        "awayPreSec": float(replay.get("awayPreSec", 14.2)),
        "totalActions": total_actions,
        "replayedActions": int(replay.get("replayedActions", len(pbp_actions))),
        "cacheHit": cache_hit,
    }
    return sanitize_for_json(state)


async def get_live_game_state_cached(
    reg: EngineRegistry,
    game_id: str,
    period: int | None = None,
    clock_sec: float | None = None,
    replay_fraction: float | None = None,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Fetch & cache raw BoxScore+PlayByPlay once, then replay Quarter/Clock requests in <10ms."""
    gid = str(game_id).zfill(10)
    cache = reg.live_cache
    entry = cache.game_raw_cache.get(gid)
    now = time.monotonic()

    if not force_refresh and entry is not None:
        ttl = cache.ttl_for_status(int(entry.get("status", 3)))
        if (now - entry["fetched_at"]) < ttl:
            return await anyio.to_thread.run_sync(
                _replay_from_cached_raw,
                entry["bx"],
                entry["pbp_actions"],
                gid,
                period,
                clock_sec,
                replay_fraction,
                True,
            )

    lock = cache.game_locks[gid]
    async with lock:
        entry = cache.game_raw_cache.get(gid)
        now = time.monotonic()
        if not force_refresh and entry is not None:
            ttl = cache.ttl_for_status(int(entry.get("status", 3)))
            if (now - entry["fetched_at"]) < ttl:
                return await anyio.to_thread.run_sync(
                    _replay_from_cached_raw,
                    entry["bx"],
                    entry["pbp_actions"],
                    gid,
                    period,
                    clock_sec,
                    replay_fraction,
                    True,
                )

        bx: dict[str, Any] = {}
        pbp_actions: list[dict[str, Any]] = []
        cdn_ok = False
        try:
            bx, pbp_actions = await anyio.to_thread.run_sync(_fetch_live_raw_sync, gid)
            if bx and (pbp_actions or int(bx.get("gameStatus", 1)) == 1):
                cdn_ok = True
        except Exception:
            cdn_ok = False

        if not cdn_ok:
            # Try stale cache first before falling back to local V3 parquet sample
            if entry is not None:
                return await anyio.to_thread.run_sync(
                    _replay_from_cached_raw,
                    entry["bx"],
                    entry["pbp_actions"],
                    gid,
                    period,
                    clock_sec,
                    replay_fraction,
                    True,
                )
            if reg.raw_v3_pbp_df is not None:
                meta_match = reg.meta_df[reg.meta_df["gameId"].astype(str).str.zfill(10) == gid]
                meta_row = meta_match.iloc[0].to_dict() if not meta_match.empty else {}
                pbp_actions, bx = await anyio.to_thread.run_sync(
                    _normalize_v3_pbp_to_cdn_actions,
                    reg.raw_v3_pbp_df,
                    gid,
                    meta_row,
                    reg.profiles_df,
                )
                if pbp_actions and bx:
                    # Mandatory 5v5 replay check before returning offline fallback state
                    check = _replay_live_pbp_state(pbp_actions, int(bx["homeTeam"]["teamId"]), int(bx["awayTeam"]["teamId"]))
                    if len(check.get("homeOnIds", [])) == 5 and len(check.get("awayOnIds", [])) == 5:
                        cdn_ok = True

        if not cdn_ok:
            raise HTTPException(
                status_code=503,
                detail={"code": "LIVE_CDN_UNAVAILABLE", "message": f"Live NBA CDN unavailable and game {gid} not found in offline V3 sample."},
            )

        cache.game_raw_cache[gid] = {
            "bx": bx,
            "pbp_actions": pbp_actions,
            "status": int(bx.get("gameStatus", 3)),
            "fetched_at": time.monotonic(),
        }

    return await anyio.to_thread.run_sync(
        _replay_from_cached_raw,
        bx,
        pbp_actions,
        gid,
        period,
        clock_sec,
        replay_fraction,
        False,
    )
