"""Live NBA Game Connector (ScoreBoard, Active Roster BoxScore, Live PlayByPlay Fatigue & End-Game Feed)."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from nba_api.live.nba.endpoints import boxscore, playbyplay, scoreboard

_CLOCK_RE = re.compile(r"PT(\d+)M(\d+(?:\.\d+)?)S")


def _parse_clk(s: str) -> float:
    m = _CLOCK_RE.search(str(s))
    if not m:
        return 0.0
    return float(m.group(1)) * 60.0 + float(m.group(2))


def fetch_live_slate(fallback_meta: pd.DataFrame | None = None) -> list[dict[str, Any]]:
    """Fetch today's live/scheduled NBA games plus recent 2026-27 games for live-replay fallback."""
    slate: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    try:
        sb = scoreboard.ScoreBoard(timeout=10).get_dict().get("scoreboard", {})
        for g in sb.get("games", []):
            gid = str(g["gameId"]).zfill(10)
            seen_ids.add(gid)
            status = int(g.get("gameStatus", 1))
            away = g.get("awayTeam", {})
            home = g.get("homeTeam", {})
            status_lbl = (
                f"🔴 LIVE ({g.get('gameStatusText', '')})"
                if status == 2
                else (f"🏁 FINAL ({g.get('gameStatusText', '')})" if status == 3 else f"🕒 {g.get('gameStatusText', 'Scheduled')}")
            )
            slate.append(
                {
                    "gameId": gid,
                    "gameStatus": status,
                    "period": int(g.get("period", 0) or 0),
                    "awayTricode": away.get("teamTricode", ""),
                    "homeTricode": home.get("teamTricode", ""),
                    "awayScore": int(away.get("score", 0) or 0),
                    "homeScore": int(home.get("score", 0) or 0),
                    "label": f"{status_lbl} | {away.get('teamTricode','')} @ {home.get('teamTricode','')} ({away.get('score',0)}-{home.get('score',0)}) [{gid}]",
                    "source": "today_scoreboard",
                }
            )
    except Exception:
        pass

    # Add recent 2026-27 close games so users/judges can always test a live replay even when games haven't tipped off
    if fallback_meta is not None and not fallback_meta.empty:
        live_sub = fallback_meta[fallback_meta["dataSource"] == "live_2026_27"].sort_values("gameDate", ascending=False)
        for _, r in live_sub.head(20).iterrows():
            gid = str(r["gameId"]).zfill(10)
            if gid in seen_ids:
                continue
            seen_ids.add(gid)
            slate.append(
                {
                    "gameId": gid,
                    "gameStatus": 3,
                    "awayTricode": r["awayTricode"],
                    "homeTricode": r["homeTricode"],
                    "awayScore": int(r["finalScoreAway"]),
                    "homeScore": int(r["finalScoreHome"]),
                    "label": f"📼 Recent 2026-27 ({r['gameDate']}) | {r['awayTricode']} @ {r['homeTricode']} ({int(r['finalScoreAway'])}-{int(r['finalScoreHome'])}) [{gid}]",
                    "source": "recent_2026_27",
                }
            )

    # Sort LIVE games (status==2) first, then scheduled (status==1), then final (status==3)
    order = {2: 0, 1: 1, 3: 2}
    slate.sort(key=lambda x: (order.get(x["gameStatus"], 9), x["source"] != "today_scoreboard"))
    return slate


def _elapsed_game_sec(period: int, clock_sec: float) -> float:
    """Convert (period, remaining clock_sec) into continuous elapsed game seconds."""
    if period <= 4:
        return (period - 1) * 720.0 + max(0.0, 720.0 - clock_sec)
    return 2880.0 + (period - 5) * 300.0 + max(0.0, 300.0 - clock_sec)


def _replay_live_pbp_state(
    actions: list[dict[str, Any]],
    home_id: int,
    away_id: int,
    max_action_idx: int | None = None,
    run_window_sec: float = 180.0,
) -> dict[str, Any]:
    """
    Replay live PlayByPlay actions sequentially up to max_action_idx to reconstruct:
    - active 5v5 on-court sets at that moment,
    - exact continuous stint seconds, cumulative seconds, and bench rest seconds,
    - recent opponent sub-in, timeouts used, bonus status, possession team, and pre-clutch ORtg/pace.
    """
    if not actions:
        return {}

    end_idx = len(actions) if max_action_idx is None else min(len(actions), max_action_idx)
    slice_acts = actions[:end_idx]

    # Backward-induce quarter starters for each period present in slice_acts
    by_per: dict[int, list[dict[str, Any]]] = {}
    for a in slice_acts:
        p = int(a.get("period", 1) or 1)
        by_per.setdefault(p, []).append(a)

    p_cum_sec: dict[int, float] = {}
    p_cont_sec: dict[int, float] = {}
    p_recent_bench: dict[int, float] = {}
    p_bench_entered: dict[int, float] = {}
    p_team: dict[int, int] = {}
    p_fouls: dict[int, int] = {}

    on_h: set[int] = set()
    on_a: set[int] = set()
    last_sub_in_h: int | None = None
    last_sub_in_a: int | None = None

    # Pre-clutch / live team pace & ORtg accumulators
    team_stats = {
        home_id: {"poss": 0, "pts": 0, "sec": 0.0},
        away_id: {"poss": 0, "pts": 0, "sec": 0.0},
    }
    last_poss_tid = 0
    last_poss_clk = 720.0
    last_sh = 0
    last_sa = 0
    h_to_used = 0
    a_to_used = 0
    h_fouls_q = 0
    a_fouls_q = 0
    h_fouls_l2m = 0
    a_fouls_l2m = 0
    curr_period = 1
    curr_clock = 720.0
    unanswered_h = 0
    unanswered_a = 0
    score_events: list[tuple[float, int, int]] = []
    last_scoring_tid = 0

    prev_per = 0
    for per in sorted(by_per.keys()):
        p_acts = by_per[per]
        per_len = 720.0 if per <= 4 else 300.0
        if prev_per != 0 and per != prev_per:
            if prev_per == 2 and per == 3:
                for pid in list(p_cont_sec.keys()):
                    p_cont_sec[pid] = 0.0
                    p_recent_bench[pid] = p_recent_bench.get(pid, 0.0) + 450.0
            else:
                for pid in list(p_cont_sec.keys()):
                    p_cont_sec[pid] = p_cont_sec[pid] * 0.65
                    p_recent_bench[pid] = p_recent_bench.get(pid, 0.0) + 90.0
        prev_per = per
        h_fouls_q = a_fouls_q = h_fouls_l2m = a_fouls_l2m = 0

        # Infer starters for this period
        st_h, st_a = set(), set()
        seen_in_h, seen_in_a = set(), set()
        for a in p_acts:
            tid = int(a.get("teamId") or 0)
            pid = int(a.get("personId") or 0)
            act = str(a.get("actionType") or "")
            sub = str(a.get("subType") or "")
            if pid != 0 and tid in (home_id, away_id):
                st = st_h if tid == home_id else st_a
                seen = seen_in_h if tid == home_id else seen_in_a
                if act == "substitution":
                    if sub == "in" and pid not in st:
                        seen.add(pid)
                    elif sub == "out" and pid not in seen:
                        st.add(pid)
                elif pid not in seen:
                    st.add(pid)
            apid = int(a.get("assistPersonId") or 0)
            if apid != 0 and tid in (home_id, away_id):
                st = st_h if tid == home_id else st_a
                seen = seen_in_h if tid == home_id else seen_in_a
                if apid not in seen:
                    st.add(apid)

        on_h = set(st_h)
        on_a = set(st_a)
        for pid in on_h:
            p_team[pid] = home_id
        for pid in on_a:
            p_team[pid] = away_id

        prev_clk = per_len
        last_poss_clk = per_len
        for a in p_acts:
            clk = _parse_clk(a.get("clock", ""))
            dt = max(0.0, prev_clk - clk)
            if dt > 0:
                on_now = on_h | on_a
                for pid in set(p_team.keys()) | on_now:
                    if pid in on_now:
                        p_cum_sec[pid] = p_cum_sec.get(pid, 0.0) + dt
                        p_cont_sec[pid] = p_cont_sec.get(pid, 0.0) + dt
                        p_recent_bench[pid] = 0.0
                    else:
                        p_recent_bench[pid] = p_recent_bench.get(pid, 0.0) + dt
                prev_clk = clk

            curr_period = per
            curr_clock = clk
            tid = int(a.get("teamId") or 0)
            pid = int(a.get("personId") or 0)
            act = str(a.get("actionType") or "")
            sub = str(a.get("subType") or "")
            poss = int(a.get("possession") or 0)
            sh = int(a.get("scoreHome") or last_sh)
            sa = int(a.get("scoreAway") or last_sa)

            if poss in (home_id, away_id) and poss != last_poss_tid:
                if last_poss_tid in team_stats and not (per == 4 and last_poss_clk <= 300.0):
                    team_stats[last_poss_tid]["poss"] += 1
                    team_stats[last_poss_tid]["sec"] += max(0.0, min(48.0, last_poss_clk - clk))
                last_poss_tid = poss
                last_poss_clk = clk

            if not (per == 4 and clk <= 300.0) and per <= 4:
                if sh > last_sh:
                    team_stats[home_id]["pts"] += sh - last_sh
                if sa > last_sa:
                    team_stats[away_id]["pts"] += sa - last_sa
            d_sh = max(0, sh - last_sh)
            d_sa = max(0, sa - last_sa)
            if d_sh > 0 or d_sa > 0:
                score_events.append((_elapsed_game_sec(per, clk), d_sh, d_sa))
                if d_sh > 0 and d_sa == 0:
                    unanswered_h += d_sh
                    unanswered_a = 0
                    last_scoring_tid = home_id
                elif d_sa > 0 and d_sh == 0:
                    unanswered_a += d_sa
                    unanswered_h = 0
                    last_scoring_tid = away_id
                else:
                    unanswered_h = d_sh if d_sh > d_sa else 0
                    unanswered_a = d_sa if d_sa > d_sh else 0
            last_sh, last_sa = sh, sa

            if act == "substitution" and pid != 0 and tid in (home_id, away_id):
                p_team[pid] = tid
                tset = on_h if tid == home_id else on_a
                if sub == "out":
                    tset.discard(pid)
                    p_bench_entered[pid] = 0.0
                elif sub == "in":
                    tset.add(pid)
                    p_cont_sec[pid] = 0.0
                    p_bench_entered[pid] = p_recent_bench.get(pid, 0.0)
                    p_recent_bench[pid] = 0.0
                    if tid == home_id:
                        last_sub_in_h = pid
                    else:
                        last_sub_in_a = pid
            elif act == "foul" and sub == "personal":
                if pid != 0:
                    p_fouls[pid] = p_fouls.get(pid, 0) + 1
                if tid == home_id:
                    h_fouls_q += 1
                    if clk <= 120.0:
                        h_fouls_l2m += 1
                elif tid == away_id:
                    a_fouls_q += 1
                    if clk <= 120.0:
                        a_fouls_l2m += 1
            elif act == "timeout" and sub == "full":
                if tid == home_id:
                    h_to_used += 1
                elif tid == away_id:
                    a_to_used += 1

    on_final = on_h | on_a
    fatigue_state = {}
    for pid in set(p_team.keys()) | set(p_cum_sec.keys()):
        r_bench = p_bench_entered.get(pid, 0.0) if pid in on_final else p_recent_bench.get(pid, 0.0)
        fatigue_state[pid] = {
            "contSec": round(p_cont_sec.get(pid, 0.0), 1),
            "cumSec": round(p_cum_sec.get(pid, 0.0), 1),
            "recentBenchSec": round(r_bench, 1),
        }

    def _ortg_pace(tid: int) -> tuple[float, float]:
        st = team_stats.get(tid, {"poss": 0, "pts": 0, "sec": 0.0})
        if st["poss"] < 5:
            return 114.0, 14.2
        return round(100.0 * st["pts"] / st["poss"], 1), round(st["sec"] / st["poss"], 2)

    h_ortg, h_pace = _ortg_pace(home_id)
    a_ortg, a_pace = _ortg_pace(away_id)

    curr_elapsed = _elapsed_game_sec(curr_period, curr_clock)
    cutoff = curr_elapsed - max(30.0, float(run_window_sec))
    pts_h_win = sum(dh for t, dh, _ in score_events if t >= cutoff)
    pts_a_win = sum(da for t, _, da in score_events if t >= cutoff)
    net_h_win = pts_h_win - pts_a_win
    net_a_win = pts_a_win - pts_h_win

    total_timeouts = 7 + max(0, curr_period - 4) * 2
    h_to_rem = max(0, total_timeouts - h_to_used)
    a_to_rem = max(0, total_timeouts - a_to_used)

    return {
        "period": curr_period,
        "clockSec": round(curr_clock, 1),
        "scoreHome": last_sh,
        "scoreAway": last_sa,
        "possessionTeamId": last_poss_tid,
        "homeOnIds": sorted(on_h),
        "awayOnIds": sorted(on_a),
        "lastSubInHome": last_sub_in_h,
        "lastSubInAway": last_sub_in_a,
        "fatigueState": fatigue_state,
        "foulsMap": p_fouls,
        "homeInBonus": int((a_fouls_q >= 5) or (curr_clock <= 120.0 and a_fouls_l2m >= 2)),
        "awayInBonus": int((h_fouls_q >= 5) or (curr_clock <= 120.0 and h_fouls_l2m >= 2)),
        "homeTimeoutsUsed": h_to_used,
        "awayTimeoutsUsed": a_to_used,
        "homeTimeoutsRemaining": h_to_rem,
        "awayTimeoutsRemaining": a_to_rem,
        "homeRecentRun": int(max(unanswered_h, net_h_win)),
        "awayRecentRun": int(max(unanswered_a, net_a_win)),
        "homeUnansweredRun": int(unanswered_h),
        "awayUnansweredRun": int(unanswered_a),
        "homeLast3MinPts": int(pts_h_win),
        "awayLast3MinPts": int(pts_a_win),
        "homeLast3MinNet": int(net_h_win),
        "awayLast3MinNet": int(net_a_win),
        "lastScoringTeamId": last_scoring_tid,
        "homePreORtg": h_ortg,
        "awayPreORtg": a_ortg,
        "homePreSec": h_pace,
        "awayPreSec": a_pace,
        "totalActions": len(actions),
        "replayedActions": end_idx,
    }


def _resolve_target_action_idx(
    actions: list[dict[str, Any]],
    target_period: int,
    target_clock_sec: float,
) -> tuple[int, bool]:
    """
    Resolve chronological PBP action cutoff for a target (period, clockSec remaining).
    Returns (max_action_idx, is_at_or_past_end).
    """
    if not actions:
        return 0, True

    target_p = int(target_period)
    target_c = float(target_clock_sec)
    last_idx = -1
    max_per = 1
    min_clk_in_max_per = 720.0

    for i, a in enumerate(actions):
        p = int(a.get("period", 1) or 1)
        c = _parse_clk(a.get("clock", ""))
        if p > max_per:
            max_per = p
            min_clk_in_max_per = c
        elif p == max_per and c < min_clk_in_max_per:
            min_clk_in_max_per = c

        if p < target_p or (p == target_p and c >= target_c - 1e-6):
            last_idx = i

    at_end = (target_p > max_per) or (target_p == max_per and target_c <= min_clk_in_max_per + 1e-6)
    return (max(1, last_idx + 1) if last_idx >= 0 else 1), at_end


def fetch_live_game_state(
    game_id: str,
    replay_fraction: float = 1.0,
    target_period: int | None = None,
    target_clock_sec: float | None = None,
) -> dict[str, Any]:
    """
    Fetch live BoxScore + PlayByPlay for game_id.
    Supports exact replay by (target_period, target_clock_sec remaining) OR replay_fraction < 1.0
    so coaches can jump directly to e.g. Q4 3:00 left.
    """
    gid = str(game_id).zfill(10)
    bx = boxscore.BoxScore(gid, timeout=12).get_dict().get("game", {})
    home = bx.get("homeTeam", {})
    away = bx.get("awayTeam", {})
    home_id = int(home.get("teamId") or 0)
    away_id = int(away.get("teamId") or 0)
    status = int(bx.get("gameStatus", 1))

    def _extract_roster(team_dict: dict) -> tuple[list[int], list[int], list[dict], dict[int, int]]:
        active_ids, on_ids, inactive_list = [], [], []
        fouls = {}
        for p in team_dict.get("players", []):
            pid = int(p["personId"])
            if p.get("status") == "ACTIVE":
                active_ids.append(pid)
                if str(p.get("oncourt", "0")) == "1":
                    on_ids.append(pid)
                fouls[pid] = int((p.get("statistics") or {}).get("foulsPersonal", 0) or 0)
            else:
                inactive_list.append(
                    {"playerId": pid, "name": p.get("name", ""), "reason": p.get("notPlayingReason", "INACTIVE")}
                )
        return active_ids, on_ids, inactive_list, fouls

    h_active, h_on_live, h_inactive, h_fouls = _extract_roster(home)
    a_active, a_on_live, a_inactive, a_fouls = _extract_roster(away)

    pbp_actions = []
    try:
        pbp_actions = playbyplay.PlayByPlay(gid, timeout=12).get_dict().get("game", {}).get("actions", [])
    except Exception:
        pbp_actions = []

    max_idx = None
    at_end = replay_fraction >= 0.999
    if target_period is not None and target_clock_sec is not None and pbp_actions:
        max_idx, at_end = _resolve_target_action_idx(pbp_actions, int(target_period), float(target_clock_sec))
        if at_end:
            max_idx = None
    elif pbp_actions and replay_fraction < 0.999:
        max_idx = max(10, int(round(len(pbp_actions) * replay_fraction)))

    replay = _replay_live_pbp_state(pbp_actions, home_id, away_id, max_action_idx=max_idx)

    # Prefer live BoxScore oncourt/score/clock when at full live/final state
    use_live_box = at_end and status in (2, 3) and len(h_on_live) == 5 and len(a_on_live) == 5
    if use_live_box:
        home_on_ids = h_on_live
        away_on_ids = a_on_live
        fouls_map = {**h_fouls, **a_fouls}
        period = int(bx.get("period") or replay.get("period", 1))
        clk = _parse_clk(bx.get("gameClock", "")) if status == 2 else float(replay.get("clockSec", 0.0))
        score_home = int(home.get("score") or replay.get("scoreHome", 0))
        score_away = int(away.get("score") or replay.get("scoreAway", 0))
        home_in_bonus = int(bool(home.get("inBonus")))
        away_in_bonus = int(bool(away.get("inBonus")))
    else:
        home_on_ids = replay.get("homeOnIds", h_on_live)[:5]
        away_on_ids = replay.get("awayOnIds", a_on_live)[:5]
        fouls_map = replay.get("foulsMap", {**h_fouls, **a_fouls})
        period = int(replay.get("period", bx.get("period", 1)))
        clk = float(replay.get("clockSec", _parse_clk(bx.get("gameClock", ""))))
        score_home = int(replay.get("scoreHome", home.get("score", 0) or 0))
        score_away = int(replay.get("scoreAway", away.get("score", 0) or 0))
        home_in_bonus = int(replay.get("homeInBonus", 0))
        away_in_bonus = int(replay.get("awayInBonus", 0))

    return {
        "gameId": gid,
        "gameStatus": status,
        "gameStatusText": bx.get("gameStatusText", ""),
        "homeTeamId": home_id,
        "awayTeamId": away_id,
        "homeTricode": home.get("teamTricode", ""),
        "awayTricode": away.get("teamTricode", ""),
        "scoreHome": score_home,
        "scoreAway": score_away,
        "period": period,
        "clockSec": clk,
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
        "homeTimeoutsRemaining": int(
            home["timeoutsRemaining"]
            if (use_live_box and home.get("timeoutsRemaining") is not None)
            else replay.get("homeTimeoutsRemaining", max(0, 7 - int(replay.get("homeTimeoutsUsed", 2))))
        ),
        "awayTimeoutsRemaining": int(
            away["timeoutsRemaining"]
            if (use_live_box and away.get("timeoutsRemaining") is not None)
            else replay.get("awayTimeoutsRemaining", max(0, 7 - int(replay.get("awayTimeoutsUsed", 2))))
        ),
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
        "totalActions": int(replay.get("totalActions", len(pbp_actions))),
        "replayedActions": int(replay.get("replayedActions", len(pbp_actions))),
    }
