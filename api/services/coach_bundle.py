"""Coach Sideline bundle orchestrator + guarded substitution & on-court enrichment."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from api.deps import EngineRegistry
from api.schemas.bundle import CoachBundleRequest
from api.serializers import df_to_records, hydration_tier_from_score, safe_height_label, sanitize_for_json
from api.services.live_service import get_live_game_state_cached
from src.clutch_foul_engine import (
    evaluate_foul_up_3,
    evaluate_trailing_foul_strategy,
    rank_foul_targets_and_inbounders,
)
from src.fatigue_gatorade import compute_gatorade_score
from src.lineup_guardrails import detect_live_attack_alerts, evaluate_timeout_trigger
from src.opponent_scouting import check_upcoming_star_rest_window
from src.substitution_engine import SubstitutionWeights, format_height


def _placeholder_player_row(
    pid: int,
    fatigue_state: dict[str, Any],
    fouls_map: dict[str, Any],
    profiles_latest_by_id: dict[int, dict[str, Any]],
    gatorade_sensitivity: float = 1.0,
) -> dict[str, Any]:
    """Build a fallback OnCourtPlayerRow for unmatched two-way/call-up players."""
    fs = fatigue_state.get(str(pid), fatigue_state.get(pid, {})) or {}
    cont_sec = float(fs.get("contSec", 180.0))
    cum_sec = float(fs.get("cumSec", 600.0))
    bench_sec = float(fs.get("recentBenchSec", 0.0))
    gat = float(
        compute_gatorade_score(
            cont_sec,
            cum_sec,
            bench_sec,
            fatigue_sensitivity=gatorade_sensitivity,
        )
    )
    prof = profiles_latest_by_id.get(int(pid), {})
    h_in = sanitize_for_json(prof.get("heightInches"))
    return {
        "playerId": int(pid),
        "playerName": str(prof.get("playerName") or f"Player #{pid}"),
        "archetype": str(prof.get("archetype") or "Unmapped / Two-Way"),
        "isStar": bool(prof.get("isStar", False)),
        "gatoradeScore": round(gat, 1),
        "hydrationTier": hydration_tier_from_score(gat),
        "contMin": round(cont_sec / 60.0, 1),
        "cumMin": round(cum_sec / 60.0, 1),
        "fouls": int(fouls_map.get(str(pid), fouls_map.get(pid, 0)) or 0),
        "heightInches": h_in,
        "heightFormatted": safe_height_label(h_in, format_height),
        "wingspanInches": sanitize_for_json(prof.get("wingspanInches")),
        "avgSpeed": sanitize_for_json(prof.get("avgSpeed")),
        "netRating": float(prof.get("shrunkNetRating", prof.get("netRating", 0.0)) or 0.0),
    }


def _enrich_on_court_list(
    raw_df: pd.DataFrame,
    expected_ids: list[int],
    fatigue_state: dict[str, Any],
    fouls_map: dict[str, Any],
    profiles_latest_by_id: dict[int, dict[str, Any]],
    gatorade_sensitivity: float = 1.0,
) -> list[dict[str, Any]]:
    """Enrich advisor OnCourt DataFrame rows with heightFormatted + hydrationTier and backfill unmatched slots."""
    by_pid: dict[int, dict[str, Any]] = {}
    for row in df_to_records(raw_df):
        pid = int(row["playerId"])
        gat = float(row.get("gatoradeScore") or 80.0)
        row["hydrationTier"] = hydration_tier_from_score(gat)
        row["heightFormatted"] = safe_height_label(row.get("heightInches"), format_height)
        row["fouls"] = int(row.get("fouls") or fouls_map.get(str(pid), 0) or 0)
        by_pid[pid] = row

    result: list[dict[str, Any]] = []
    for pid in expected_ids:
        if pid in by_pid:
            result.append(by_pid[pid])
        else:
            result.append(
                _placeholder_player_row(pid, fatigue_state, fouls_map, profiles_latest_by_id, gatorade_sensitivity)
            )
    # Preserve any extra matched rows if expected_ids was empty
    if not expected_ids:
        result = list(by_pid.values())
    return result


def run_guarded_substitutions(
    reg: EngineRegistry,
    season_year: str,
    own_team: str,
    opp_team: str,
    own_on_ids: list[int],
    opp_on_ids: list[int],
    fatigue_state: dict[str, Any],
    recent_opp_sub_in_id: int | None,
    game_period: int,
    clock_sec: float,
    score_margin: int,
    active_own_ids: list[int] | None,
    active_opp_ids: list[int] | None,
    fouls_map: dict[str, Any],
    weights: SubstitutionWeights,
    include_all_swaps: bool = False,
) -> dict[str, Any]:
    """Run SubstitutionAdvisor.recommend_substitutions with strict empty-roster and two-way guards."""
    season_profs = reg.profiles_df[reg.profiles_df["seasonYear"] == season_year]
    known_ids = set(season_profs["playerId"].astype(int).tolist()) if not season_profs.empty else set()
    matched_own = [int(p) for p in own_on_ids if int(p) in known_ids]
    matched_opp = [int(p) for p in opp_on_ids if int(p) in known_ids]
    unmatched = sorted({int(p) for p in (own_on_ids + opp_on_ids) if int(p) not in known_ids})

    # Convert JSON string-keyed maps into int keys expected by src/
    int_fatigue = {int(k): v for k, v in fatigue_state.items()} if fatigue_state else {}
    int_fouls = {int(k): int(v) for k, v in fouls_map.items()} if fouls_map else {}

    own_pool = set(int(p) for p in (active_own_ids or []))
    if not own_pool:
        own_pool = set(
            season_profs[season_profs["teamTricode"] == own_team]["playerId"].astype(int).tolist()
        )
    matched_bench = [int(p) for p in own_pool if int(p) in known_ids and int(p) not in set(own_on_ids)]

    if not matched_own or not matched_opp or not matched_bench:
        return {
            "context": {
                "seasonYear": season_year,
                "ownTeam": own_team,
                "oppTeam": opp_team,
                "period": game_period,
                "clockSec": clock_sec,
                "scoreMargin": score_margin,
                "ownStarsOn": 0,
                "oppStarsOn": 0,
                "oppStarsResting": [],
                "isStarRestingWindow": False,
                "ownAvgNet": 0.0,
                "oppAvgNet": 0.0,
                "ownAvgGatorade": 80.0,
                "oppAvgGatorade": 80.0,
                "oppMinGatorade": 80.0,
                "ownRimProtectorsOn": 0,
                "ownShootersOn": 0,
                "oppRimProtectorsOn": 0,
                "oppShootersOn": 0,
            },
            "ownOnCourt": _enrich_on_court_list(
                pd.DataFrame(), own_on_ids, fatigue_state, fouls_map, reg.profiles_latest_by_id, weights.gatorade_sensitivity
            ),
            "oppOnCourt": _enrich_on_court_list(
                pd.DataFrame(), opp_on_ids, fatigue_state, fouls_map, reg.profiles_latest_by_id, weights.gatorade_sensitivity
            ),
            "topSubInRecommendations": [],
            "allSwapRecommendations": [],
            "unmatchedPlayerIds": unmatched,
            "warning": "INSUFFICIENT_MATCHED_ROSTER",
        }

    rec_res = reg.advisor.recommend_substitutions(
        season_year=season_year,
        own_team=own_team,
        opp_team=opp_team,
        own_on_ids=own_on_ids,
        opp_on_ids=opp_on_ids,
        player_fatigue_state=int_fatigue,
        recent_opp_sub_in_id=recent_opp_sub_in_id,
        game_period=game_period,
        clock_sec=clock_sec,
        score_margin=score_margin,
        active_own_ids=active_own_ids,
        active_opp_ids=active_opp_ids,
        fouls_map=int_fouls,
        weights=weights,
    )

    warning = "PARTIAL_ROSTER_UNMATCHED" if unmatched else None
    all_swaps_df = rec_res.get("allSwapRecommendations", pd.DataFrame())
    top_swaps_df = rec_res.get("topSubInRecommendations", pd.DataFrame())
    return {
        "context": sanitize_for_json(rec_res["context"]),
        "ownOnCourt": _enrich_on_court_list(
            rec_res["ownOnCourt"],
            own_on_ids,
            fatigue_state,
            fouls_map,
            reg.profiles_latest_by_id,
            weights.gatorade_sensitivity,
        ),
        "oppOnCourt": _enrich_on_court_list(
            rec_res["oppOnCourt"],
            opp_on_ids,
            fatigue_state,
            fouls_map,
            reg.profiles_latest_by_id,
            weights.gatorade_sensitivity,
        ),
        "topSubInRecommendations": df_to_records(top_swaps_df),
        "allSwapRecommendations": df_to_records(all_swaps_df) if include_all_swaps else [],
        "unmatchedPlayerIds": unmatched,
        "warning": warning,
    }


async def build_coach_sideline_bundle(reg: EngineRegistry, req: CoachBundleRequest) -> dict[str, Any]:
    """Assemble the complete Coach Sideline iPad payload in one low-latency round-trip."""
    lst = await get_live_game_state_cached(
        reg,
        req.gameId,
        period=req.period,
        clock_sec=req.clockSec,
        force_refresh=req.forceRefresh,
    )

    is_home = req.coachSide == "Home"
    h_tri = lst["homeTricode"] or ""
    a_tri = lst["awayTricode"] or ""
    own_tri = h_tri if is_home else a_tri
    opp_tri = a_tri if is_home else h_tri
    own_score = int(lst["scoreHome"] if is_home else lst["scoreAway"])
    opp_score = int(lst["scoreAway"] if is_home else lst["scoreHome"])
    own_margin = own_score - opp_score
    own_on = [int(p) for p in (lst["homeOnIds"] if is_home else lst["awayOnIds"])]
    opp_on = [int(p) for p in (lst["awayOnIds"] if is_home else lst["homeOnIds"])]
    own_active = [int(p) for p in (lst["homeActiveIds"] if is_home else lst["awayActiveIds"])]
    opp_active = [int(p) for p in (lst["awayActiveIds"] if is_home else lst["homeActiveIds"])]
    own_bench_ids = [int(pid) for pid in own_active if pid not in set(own_on)]
    own_to_rem = int(lst["homeTimeoutsRemaining"] if is_home else lst["awayTimeoutsRemaining"])
    opp_to_rem = int(lst["awayTimeoutsRemaining"] if is_home else lst["homeTimeoutsRemaining"])
    opp_run = int(lst["awayRecentRun"] if is_home else lst["homeRecentRun"])
    last_opp_sub = lst["lastSubInAway"] if is_home else lst["lastSubInHome"]

    weights_dc = SubstitutionWeights(**req.weights.model_dump())

    sub_payload = None
    sub_status = "WAITING_5V5_LOCK"
    to_trig = None
    atk_alerts: list[dict[str, Any]] = []
    rest_alert: dict[str, Any] | None = None

    if lst["gameStatus"] == 1 and lst["totalActions"] == 0:
        sub_status = "PRE_TIPOFF"
    elif len(own_on) == 5 and len(opp_on) == 5:
        sub_payload = run_guarded_substitutions(
            reg=reg,
            season_year="2026-27",
            own_team=own_tri,
            opp_team=opp_tri,
            own_on_ids=own_on,
            opp_on_ids=opp_on,
            fatigue_state=lst["fatigueState"],
            recent_opp_sub_in_id=last_opp_sub,
            game_period=int(lst["period"]),
            clock_sec=float(lst["clockSec"]),
            score_margin=own_margin,
            active_own_ids=own_active,
            active_opp_ids=opp_active,
            fouls_map=lst["foulsMap"],
            weights=weights_dc,
        )
        sub_status = "UNMATCHED_ROSTER" if sub_payload.get("warning") == "INSUFFICIENT_MATCHED_ROSTER" else "READY"

        int_fatigue = {int(k): v for k, v in lst["fatigueState"].items()}
        to_trig = sanitize_for_json(
            evaluate_timeout_trigger(
                own_on_ids=own_on,
                fatigue_state=int_fatigue,
                opp_scoring_run=opp_run,
                margin=own_margin,
                period=int(lst["period"]),
                clock_sec=float(lst["clockSec"]),
                timeouts_remaining=own_to_rem,
                profiles_df=reg.profiles_df,
            )
        )
        atk_alerts = sanitize_for_json(
            detect_live_attack_alerts(
                own_on_ids=own_on,
                opp_on_ids=opp_on,
                profiles_df=reg.profiles_df,
                h2h_defender_cards_df=reg.h2h_def_cards,
                own_bench_ids=own_bench_ids,
                season_year="2026-27",
            )
        )

    if opp_tri:
        try:
            rest_alert = sanitize_for_json(
                check_upcoming_star_rest_window(
                    reg.rot_df,
                    opp_tri,
                    period=int(lst["period"]),
                    clock_sec=float(lst["clockSec"]),
                    lookahead_sec=120.0,
                    season_year="2026-27",
                )
            )
        except ValueError:
            rest_alert = None

    endgame_quick = None
    foul_targets_quick = None
    if lst["isClutchWindow"] and req.includeEndgameSummary:
        poss_is_home = lst["possessionTeamId"] == lst["homeTeamId"]
        off_is_home = poss_is_home if lst["possessionTeamId"] in (lst["homeTeamId"], lst["awayTeamId"]) else is_home
        m_eg = (int(lst["scoreHome"]) - int(lst["scoreAway"])) if off_is_home else (int(lst["scoreAway"]) - int(lst["scoreHome"]))
        clk_raw = float(lst["clockSec"])

        eg_raw = reg.rec.evaluate_strategies(
            start_clock=max(0.5, clk_raw),
            margin_off=m_eg,
            is_ot=int(lst["period"] >= 5),
            is_home_off=int(off_is_home),
            def_in_bonus=int(lst["homeInBonus"] if off_is_home else lst["awayInBonus"]),
            off_timeouts_used=int(lst["homeTimeoutsUsed"] if off_is_home else lst["awayTimeoutsUsed"]),
            def_timeouts_used=int(lst["awayTimeoutsUsed"] if off_is_home else lst["homeTimeoutsUsed"]),
            off_pre_ortg=float(lst["homePreORtg"] if off_is_home else lst["awayPreORtg"]),
            def_pre_ortg=float(lst["awayPreORtg"] if off_is_home else lst["homePreORtg"]),
            off_pre_sec=float(lst["homePreSec"] if off_is_home else lst["awayPreSec"]),
            def_pre_sec=float(lst["awayPreSec"] if off_is_home else lst["homePreSec"]),
            top_k=80,
        )
        eg_clean = sanitize_for_json(eg_raw)

        opp_ft_list = [0.78]
        own_ft_mean = 0.82
        if opp_on:
            ft_raw = rank_foul_targets_and_inbounders(
                reg.clutch_ft_df,
                opp_on_ids=opp_on,
                own_bench_ids=own_bench_ids,
                season_year="2026-27",
                own_on_ids=own_on,
            )
            foul_targets_quick = sanitize_for_json(ft_raw)
            if not ft_raw["foulTargets"].empty:
                opp_ft_list = [float(x) for x in ft_raw["foulTargets"]["shrunkClutchFtPct"].tolist()]
            if not ft_raw["ownOnCourtFtSummary"].empty:
                own_ft_mean = float(ft_raw["ownOnCourtFtSummary"]["shrunkClutchFtPct"].mean())

        trailing_foul = None
        foul_up_3 = None
        opp_in_bon = bool(lst["awayInBonus"] if is_home else lst["homeInBonus"])
        if own_margin < 0 and clk_raw <= 60.0:
            # Pass raw clk_raw (no max(2.0, clk_raw) clamp per canonical contract #5)
            trailing_foul = sanitize_for_json(
                evaluate_trailing_foul_strategy(
                    recommender=reg.rec,
                    seconds_remaining=clk_raw,
                    margin=own_margin,
                    opp_in_bonus=opp_in_bon,
                    timeouts_left=own_to_rem,
                    opp_timeouts_left=opp_to_rem,
                    opp_on_ft_pct=opp_ft_list,
                    is_home_trailing=int(is_home),
                    is_ot=int(lst["period"] >= 5),
                    include_boundary_analysis=req.includeBoundaryAnalysis,
                )
            )
        if own_margin == 3 and clk_raw <= 24.0:
            foul_up_3 = sanitize_for_json(
                evaluate_foul_up_3(
                    recommender=reg.rec,
                    seconds_remaining=min(max(clk_raw, 0.5), 24.0),
                    opp_ft_pct=float(np.mean(opp_ft_list)),
                    own_ft_pct=own_ft_mean,
                    opp_timeouts_left=opp_to_rem,
                    own_timeouts_left=own_to_rem,
                    is_home_leading=int(is_home),
                    is_ot=int(lst["period"] >= 5),
                )
            )

        endgame_quick = {
            "strategySummary": eg_clean,
            "trailingFoul": trailing_foul,
            "foulUp3": foul_up_3,
        }

    return {
        "gameState": lst,
        "coachSide": req.coachSide,
        "ownTricode": own_tri,
        "oppTricode": opp_tri,
        "ownScore": own_score,
        "oppScore": opp_score,
        "ownMargin": own_margin,
        "ownTimeoutsRemaining": own_to_rem,
        "oppTimeoutsRemaining": opp_to_rem,
        "oppRecentRun": opp_run,
        "ownBenchIds": own_bench_ids,
        "substitution": sub_payload,
        "substitutionStatus": sub_status,
        "timeoutTrigger": to_trig,
        "attackAlerts": atk_alerts,
        "starRestAlert": rest_alert,
        "endgameQuickCall": endgame_quick,
        "foulTargetsQuick": foul_targets_quick,
    }
