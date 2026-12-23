"""Possession reconstruction and pace/outcome feature engineering from NBA PBP."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from src.data_loader import PROCESSED_DIR, load_archive_pbp, load_live_2026_27_pbp


def _classify_outcome(
    has_made_3: bool,
    has_made_2: bool,
    has_miss_3: bool,
    has_miss_2: bool,
    has_ft: bool,
    has_tov: bool,
    has_steal: bool,
    has_dreb: bool,
    has_int_foul: bool,
    has_period_end: bool,
    points: int,
) -> str:
    """Assign a mutually exclusive, basketball-meaningful possession outcome."""
    if has_int_foul and has_ft:
        return "Intentional Foul FT"
    if has_made_3:
        return "Made 3PT" if points >= 3 else "Made 2PT"
    if has_made_2:
        return "Made 2PT"
    if has_ft and not (has_made_2 or has_made_3):
        return "FT Trip"
    if has_tov:
        return "Live Turnover" if has_steal else "Dead Turnover"
    if has_miss_3:
        return "Missed 3PT (DREB)" if has_dreb or not has_period_end else "End of Period"
    if has_miss_2:
        return "Missed 2PT (DREB)" if has_dreb or not has_period_end else "End of Period"
    if has_period_end:
        return "End of Period"
    return "Other / Non-Shot"


def build_possessions(pbp: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Convert raw canonical PBP events into possession-level rows with leak-free pre-clutch priors."""
    meta_idx = meta.set_index("gameId")
    home_tid_map = meta_idx["homeTeamId"].to_dict()
    away_tid_map = meta_idx["awayTeamId"].to_dict()
    home_tri_map = meta_idx["homeTricode"].to_dict()
    away_tri_map = meta_idx["awayTricode"].to_dict()
    home_won_map = meta_idx["homeWon"].to_dict()
    season_map = meta_idx["season"].to_dict()
    po_map = meta_idx["isPlayoff"].to_dict()
    src_map = meta_idx["dataSource"].to_dict()

    # Keep only rows with valid possession or period/game boundaries
    df = pbp.sort_values(["gameId", "period", "orderNumber", "actionNumber"]).copy()

    # Pre-extract numpy arrays for fast linear scan over ~2.2M events
    gids = df["gameId"].to_numpy()
    periods = df["period"].to_numpy()
    clocks = df["clockSeconds"].to_numpy()
    poss_arr = df["possession"].to_numpy()
    tids = df["teamId"].to_numpy()
    acts = df["actionType"].fillna("").astype(str).to_numpy()
    subs = df["subType"].fillna("").astype(str).to_numpy()
    descs = df["descriptor"].fillna("").astype(str).to_numpy()
    res = df["shotResult"].fillna("").astype(str).to_numpy()
    sdist = pd.to_numeric(df["shotDistance"], errors="coerce").fillna(-1.0).to_numpy()
    sh_arr = df["scoreHome"].to_numpy()
    sa_arr = df["scoreAway"].to_numpy()

    rows = []
    n = len(df)

    curr_gid = None
    h_id = 0
    a_id = 0

    # Game-level state trackers (updated strictly sequentially)
    h_fouls_q = 0
    a_fouls_q = 0
    h_fouls_l2m = 0
    a_fouls_l2m = 0
    h_timeouts_used = 0
    a_timeouts_used = 0
    curr_period = 0

    # Pre-clutch cumulative accumulators (strictly before period==4 & clock<=300)
    pre_stats = {}

    def _reset_pre():
        return {
            "poss": 0,
            "pts": 0,
            "sec": 0.0,
            "fga": 0,
            "fg3a": 0,
            "fta_trips": 0,
            "tov": 0,
        }

    # Current possession state
    p_active = False
    p_off_id = 0
    p_period = 0
    p_start_clock = 0.0
    p_end_clock = 0.0
    p_sh_start = 0
    p_sa_start = 0
    p_sh_end = 0
    p_sa_end = 0
    p_last_clock = 300.0
    p_fouls_off_start = 0
    p_fouls_def_start = 0
    p_def_bonus_start = False
    p_off_to_used_start = 0
    p_def_to_used_start = 0

    # Within-possession event accumulators
    p_made3 = False
    p_made2 = False
    p_miss3 = False
    p_miss2 = False
    p_rim_att = False
    p_mid_att = False
    p_ft = False
    p_ft_made = 0
    p_ft_att = 0
    p_tov = False
    p_steal = False
    p_dreb = False
    p_oreb_cnt = 0
    p_timeout_during = False
    p_foul_drawn = False
    p_int_foul = False
    p_period_end = False
    p_shot_end_clock = np.nan
    p_started_with_steal = False

    def _flush_possession():
        nonlocal p_active
        if not p_active or p_off_id == 0:
            p_active = False
            return

        def_id = a_id if p_off_id == h_id else h_id
        is_home_off = 1 if p_off_id == h_id else 0

        pts_off = (p_sh_end - p_sh_start) if is_home_off else (p_sa_end - p_sa_start)
        pts_def = (p_sa_end - p_sa_start) if is_home_off else (p_sh_end - p_sh_start)
        # Guard rare technical foul score edge cases
        pts_off = max(0, int(pts_off))

        # Effective possession clock end: only use last-shot clock if possession ended on a missed shot + DREB
        eff_end_clock = p_end_clock
        if (p_miss2 or p_miss3) and not (p_made2 or p_made3 or p_ft or p_tov) and not np.isnan(p_shot_end_clock):
            eff_end_clock = min(p_start_clock, p_shot_end_clock)

        poss_sec = max(0.0, float(p_start_clock - eff_end_clock))
        # Clamp rare data-entry outliers (>60s)
        poss_sec_clean = min(poss_sec, 48.0)

        # Update pre-clutch accumulator if strictly before last 5:00 of Q4
        is_pre_clutch = (p_period < 4) or (p_period == 4 and p_start_clock > 300.0)
        if is_pre_clutch and p_off_id in pre_stats:
            st = pre_stats[p_off_id]
            st["poss"] += 1
            st["pts"] += pts_off
            st["sec"] += poss_sec_clean
            if p_made3 or p_miss3 or p_made2 or p_miss2:
                st["fga"] += 1
            if p_made3 or p_miss3:
                st["fg3a"] += 1
            if p_ft:
                st["fta_trips"] += 1
            if p_tov:
                st["tov"] += 1

        # Record clutch / late-game possessions (last 5:00 of Q4 OR any OT)
        is_clutch_window = (p_period == 4 and p_start_clock <= 300.0) or (p_period >= 5)
        if is_clutch_window:
            score_off_start = p_sh_start if is_home_off else p_sa_start
            score_def_start = p_sa_start if is_home_off else p_sh_start
            margin_off = score_off_start - score_def_start

            outcome = _classify_outcome(
                p_made3,
                p_made2,
                p_miss3,
                p_miss2,
                p_ft,
                p_tov,
                p_steal,
                p_dreb,
                p_int_foul,
                p_period_end,
                pts_off,
            )

            off_pre = pre_stats.get(p_off_id, _reset_pre())
            def_pre = pre_stats.get(def_id, _reset_pre())
            off_poss_n = max(1, off_pre["poss"])
            def_poss_n = max(1, def_pre["poss"])

            rows.append(
                {
                    "gameId": curr_gid,
                    "season": season_map.get(curr_gid, ""),
                    "isPlayoff": bool(po_map.get(curr_gid, False)),
                    "dataSource": src_map.get(curr_gid, ""),
                    "period": int(p_period),
                    "isOT": bool(p_period >= 5),
                    "startClock": round(float(p_start_clock), 2),
                    "endClock": round(float(eff_end_clock), 2),
                    "possSeconds": round(poss_sec_clean, 2),
                    "offTeamId": int(p_off_id),
                    "defTeamId": int(def_id),
                    "offTricode": home_tri_map.get(curr_gid, "") if is_home_off else away_tri_map.get(curr_gid, ""),
                    "defTricode": away_tri_map.get(curr_gid, "") if is_home_off else home_tri_map.get(curr_gid, ""),
                    "isHomeOff": is_home_off,
                    "scoreOffStart": int(score_off_start),
                    "scoreDefStart": int(score_def_start),
                    "marginOffStart": int(margin_off),
                    "absMarginStart": int(abs(margin_off)),
                    "offRole": "Leading" if margin_off > 0 else ("Trailing" if margin_off < 0 else "Tied"),
                    "pointsOff": int(pts_off),
                    "pointsDefTech": int(pts_def),
                    "outcome": outcome,
                    "had3PA": int(p_made3 or p_miss3),
                    "had2PA": int(p_made2 or p_miss2),
                    "hadRimAtt": int(p_rim_att),
                    "hadMidAtt": int(p_mid_att),
                    "hadFT": int(p_ft),
                    "ftMade": int(p_ft_made),
                    "ftAtt": int(p_ft_att),
                    "hadTOV": int(p_tov),
                    "hadStealAgainst": int(p_steal),
                    "startedWithSteal": int(p_started_with_steal),
                    "orebCount": int(p_oreb_cnt),
                    "hadOREB": int(p_oreb_cnt > 0),
                    "hadTimeout": int(p_timeout_during),
                    "wasFoulDrawn": int(p_foul_drawn),
                    "wasIntentionalFoul": int(p_int_foul),
                    "defInBonus": int(p_def_bonus_start),
                    "offTeamFoulsQ": int(p_fouls_off_start),
                    "defTeamFoulsQ": int(p_fouls_def_start),
                    "offTimeoutsUsed": int(p_off_to_used_start),
                    "defTimeoutsUsed": int(p_def_to_used_start),
                    # Pre-clutch leak-free team priors (computed from minutes 0..43)
                    "offPreORtg": round(100.0 * off_pre["pts"] / off_poss_n, 2),
                    "offPreSecPerPoss": round(off_pre["sec"] / off_poss_n, 2),
                    "offPre3PARate": round(off_pre["fg3a"] / max(1, off_pre["fga"]), 3),
                    "offPreTOVRate": round(off_pre["tov"] / off_poss_n, 3),
                    "defPreORtg": round(100.0 * def_pre["pts"] / def_poss_n, 2),
                    "defPreSecPerPoss": round(def_pre["sec"] / def_poss_n, 2),
                    "homeWon": int(home_won_map.get(curr_gid, 0)),
                    "offWon": int(home_won_map.get(curr_gid, 0)) if is_home_off else (1 - int(home_won_map.get(curr_gid, 0))),
                }
            )
        p_active = False

    def _start_possession(off_id: int, period: int, start_clk: float, sh: int, sa: int):
        nonlocal p_active, p_off_id, p_period, p_start_clock, p_end_clock
        nonlocal p_sh_start, p_sa_start, p_sh_end, p_sa_end
        nonlocal p_fouls_off_start, p_fouls_def_start, p_def_bonus_start
        nonlocal p_off_to_used_start, p_def_to_used_start
        nonlocal p_made3, p_made2, p_miss3, p_miss2, p_rim_att, p_mid_att
        nonlocal p_ft, p_ft_made, p_ft_att, p_tov, p_steal, p_dreb, p_oreb_cnt
        nonlocal p_timeout_during, p_foul_drawn, p_int_foul, p_period_end, p_shot_end_clock, p_started_with_steal

        p_active = True
        p_off_id = off_id
        p_period = period
        p_start_clock = start_clk
        p_end_clock = start_clk
        p_sh_start = sh
        p_sa_start = sa
        p_sh_end = sh
        p_sa_end = sa

        if off_id == h_id:
            p_fouls_off_start = h_fouls_q
            p_fouls_def_start = a_fouls_q
            p_def_bonus_start = (a_fouls_q >= 5) or (start_clk <= 120.0 and a_fouls_l2m >= 2)
            p_off_to_used_start = h_timeouts_used
            p_def_to_used_start = a_timeouts_used
        else:
            p_fouls_off_start = a_fouls_q
            p_fouls_def_start = h_fouls_q
            p_def_bonus_start = (h_fouls_q >= 5) or (start_clk <= 120.0 and h_fouls_l2m >= 2)
            p_off_to_used_start = a_timeouts_used
            p_def_to_used_start = h_timeouts_used

        p_made3 = p_made2 = p_miss3 = p_miss2 = p_rim_att = p_mid_att = False
        p_ft = p_tov = p_steal = p_dreb = p_timeout_during = p_foul_drawn = p_int_foul = p_period_end = False
        p_ft_made = p_ft_att = p_oreb_cnt = 0
        p_shot_end_clock = np.nan
        p_started_with_steal = False

    for i in range(n):
        gid = gids[i]
        if gid != curr_gid:
            _flush_possession()
            curr_gid = gid
            h_id = int(home_tid_map.get(gid, 0) or 0)
            a_id = int(away_tid_map.get(gid, 0) or 0)
            h_fouls_q = a_fouls_q = h_fouls_l2m = a_fouls_l2m = 0
            h_timeouts_used = a_timeouts_used = 0
            curr_period = 0
            pre_stats = {h_id: _reset_pre(), a_id: _reset_pre()}
            p_last_clock = 720.0

        per = int(periods[i])
        clk = float(clocks[i])
        act = acts[i]
        sub = subs[i]
        desc = descs[i]
        tid = int(tids[i])
        poss_tid = int(poss_arr[i])
        sh = int(sh_arr[i])
        sa = int(sa_arr[i])

        if per != curr_period:
            _flush_possession()
            curr_period = per
            h_fouls_q = a_fouls_q = h_fouls_l2m = a_fouls_l2m = 0
            p_last_clock = 720.0 if per <= 4 else 300.0

        # Handle period/game boundary events
        if act == "period" and sub == "end":
            if p_active:
                p_end_clock = clk
                p_sh_end = sh
                p_sa_end = sa
                p_period_end = True
                _flush_possession()
            continue
        if act == "game":
            if act == "game" and p_active:
                _flush_possession()
            continue

        # Switch possession when valid possessing teamId flips
        if poss_tid != 0 and (not p_active or poss_tid != p_off_id):
            prev_end_clk = p_end_clock if p_active else p_last_clock
            prev_sh = p_sh_end if p_active else sh
            prev_sa = p_sa_end if p_active else sa
            prev_ended_on_miss = p_active and (p_miss2 or p_miss3 or (p_ft and not p_made2 and not p_made3))
            _flush_possession()

            # Start clock: if starting on defensive rebound or steal, use current event clock;
            # after made basket/FT or turnover, clock starts from previous possession's end clock.
            if act in ("rebound", "steal"):
                start_clk = clk
                start_sh, start_sa = sh, sa
            elif act == "jumpball":
                start_clk = clk
                start_sh, start_sa = sh, sa
            else:
                start_clk = prev_end_clk if not prev_ended_on_miss else max(clk, prev_end_clk)
                start_sh, start_sa = prev_sh, prev_sa

            if start_clk < clk:
                start_clk = clk
            _start_possession(poss_tid, per, start_clk, start_sh, start_sa)

        # Accumulate current event into active possession
        if p_active:
            p_end_clock = clk
            p_sh_end = sh
            p_sa_end = sa
            p_last_clock = clk

            if act == "3pt":
                if res[i] == "Made":
                    p_made3 = True
                    p_shot_end_clock = np.nan
                else:
                    p_miss3 = True
                    p_shot_end_clock = clk
            elif act == "2pt":
                if sub in ("Layup", "DUNK") or (0 <= sdist[i] <= 4.5):
                    p_rim_att = True
                else:
                    p_mid_att = True
                if res[i] == "Made":
                    p_made2 = True
                    p_shot_end_clock = np.nan
                else:
                    p_miss2 = True
                    p_shot_end_clock = clk
            elif act == "freethrow":
                p_ft = True
                p_shot_end_clock = np.nan
                p_ft_att += 1
                if res[i] == "Made":
                    p_ft_made += 1
            elif act == "turnover":
                p_tov = True
                p_shot_end_clock = np.nan
            elif act == "steal":
                p_steal = True
                p_started_with_steal = True
            elif act == "rebound":
                if sub == "offensive":
                    # Only count live FG offensive rebounds (not dead-ball between FTs)
                    if (p_miss2 or p_miss3) and not p_ft:
                        p_oreb_cnt += 1
                        p_shot_end_clock = np.nan
                elif sub == "defensive":
                    p_dreb = True
            elif act == "timeout" and sub == "full":
                p_timeout_during = True
            elif act == "foul":
                if sub == "personal":
                    if tid != p_off_id:
                        p_foul_drawn = True
                        if "take" in desc or (
                            per >= 4
                            and clk <= 90.0
                            and desc in ("", "personal")
                        ):
                            p_int_foul = True

        # Update team foul & timeout counters AFTER starting possession snapshot
        if act == "foul" and sub == "personal":
            if tid == h_id:
                h_fouls_q += 1
                if clk <= 120.0:
                    h_fouls_l2m += 1
            elif tid == a_id:
                a_fouls_q += 1
                if clk <= 120.0:
                    a_fouls_l2m += 1
        elif act == "timeout" and sub == "full":
            if tid == h_id:
                h_timeouts_used += 1
            elif tid == a_id:
                a_timeouts_used += 1

    _flush_possession()
    out = pd.DataFrame(rows)
    out = _enrich_post_possession_targets(out)
    return out


def _enrich_post_possession_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Add pace tiers, possession math, recent momentum, and forward outcome targets."""
    if df.empty:
        return df

    df = df.sort_values(["gameId", "period", "startClock"], ascending=[True, True, False]).reset_index(drop=True)
    df["possIndexClutch"] = df.groupby("gameId").cumcount()

    # Pace tiers focused on end-game clock management
    df["paceTier"] = np.where(
        df["possSeconds"] < 8.0,
        "Fast (<8s)",
        np.where(df["possSeconds"] <= 16.0, "Normal (8-16s)", "Slow (>16s)"),
    )

    # Possession math: seconds remaining per point of margin (for trailing/leading context)
    df["secPerPointGap"] = np.where(
        df["absMarginStart"] > 0,
        df["startClock"] / df["absMarginStart"],
        df["startClock"],
    )
    # Approximate possessions left per team (NBA end-game avg ~14-18s)
    df["estPossRemainingTotal"] = df["startClock"] / 15.0

    # Prior-possession momentum within same game (strictly past)
    prev_pts_off = df.groupby("gameId")["pointsOff"].shift(1).fillna(0)
    prev2_pts_off = df.groupby("gameId")["pointsOff"].shift(2).fillna(0)
    # Since possessions alternate, shift(1) is opponent's last possession, shift(2) is own last possession
    df["oppLastPossPts"] = prev_pts_off
    df["ownLastPossPts"] = prev2_pts_off

    # Next-possession opponent points (for net possession evaluation, strictly same game)
    next_pts_opp = df.groupby("gameId")["pointsOff"].shift(-1)
    next_outcome_opp = df.groupby("gameId")["outcome"].shift(-1)
    df["nextOppPossPts"] = next_pts_opp
    df["netPossPts"] = df["pointsOff"] - df["nextOppPossPts"]
    df["nextOppOutcome"] = next_outcome_opp

    # Flag whether previous possession ended in a steal / turnover against offense
    # (useful for live-ball vs dead-ball pace analysis)
    prev_outcome = df.groupby("gameId")["outcome"].shift(1).fillna("")
    df["startedAfterOppOutcome"] = prev_outcome

    # Mark live-ball turnover accurately using whether the next possession started with a steal
    next_started_steal = df.groupby("gameId")["startedWithSteal"].shift(-1).fillna(0).astype(int) == 1
    is_live_tov = (df["hadTOV"] == 1) & ((df["hadStealAgainst"] == 1) | next_started_steal)
    df.loc[is_live_tov & (df["outcome"] == "Dead Turnover"), "outcome"] = "Live Turnover"
    df["hadLiveTOV"] = is_live_tov.astype(int)

    return df


def build_and_save_all() -> Path:
    """Build clutch possession dataset across all archive + live 2026-27 games and save to parquet."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    arch_pbp, arch_meta = load_archive_pbp()
    live_pbp, live_meta = load_live_2026_27_pbp()

    all_pbp = pd.concat([arch_pbp, live_pbp], ignore_index=True)
    all_meta = pd.concat([arch_meta, live_meta], ignore_index=True)

    poss = build_possessions(all_pbp, all_meta)

    poss_path = PROCESSED_DIR / "clutch_possessions.parquet"
    meta_path = PROCESSED_DIR / "games_metadata.parquet"
    poss.to_parquet(poss_path, index=False)
    all_meta.to_parquet(meta_path, index=False)
    print(f"Saved {len(poss)} clutch possessions across {poss['gameId'].nunique()} games to {poss_path}")
    return poss_path


if __name__ == "__main__":
    build_and_save_all()
