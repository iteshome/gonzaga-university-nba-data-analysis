"""Opponent-specific late-game vulnerability profiles and star-resting rotation timing windows."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"

SEASON_RECENCY_WEIGHTS: dict[str, float] = {
    "2023-24": 0.50,
    "2024-25": 0.75,
    "2025-26": 1.00,
    "2026-27": 1.25,
}

ROTATION_SEASONS = ["2023-24", "2024-25", "2025-26"]


def _fmt_clock_mmss(clock_sec: float) -> str:
    sec = max(0, int(round(float(clock_sec))))
    return f"{sec // 60}:{sec % 60:02d}"


def _build_team_id_map(meta_df: pd.DataFrame) -> dict[int, str]:
    h = meta_df[["homeTeamId", "homeTricode"]].rename(
        columns={"homeTeamId": "teamId", "homeTricode": "teamTricode"}
    )
    a = meta_df[["awayTeamId", "awayTricode"]].rename(
        columns={"awayTeamId": "teamId", "awayTricode": "teamTricode"}
    )
    tmap = pd.concat([h, a], ignore_index=True).dropna().drop_duplicates()
    return {int(r["teamId"]): str(r["teamTricode"]) for _, r in tmap.iterrows()}


def _extract_late_game_shots(meta_df: pd.DataFrame) -> pd.DataFrame:
    """Extract shot-level late-game 3PT and rim defense events from fatigue events + 2026-27 live sample."""
    g_meta = meta_df[["gameId", "homeTeamId", "awayTeamId", "homeTricode", "awayTricode"]].drop_duplicates("gameId")

    # 1. Historical 2023-24..2025-26 shots from player_fatigue_events
    pfe = pd.read_parquet(
        PROCESSED_DIR / "player_fatigue_events.parquet",
        columns=["gameId", "seasonYear", "period", "clockSeconds", "teamId", "is3PT", "shotDistance", "made", "isTurnover"],
    )
    pfe_late = pfe[
        (pfe["isTurnover"] == 0)
        & (((pfe["period"] == 4) & (pfe["clockSeconds"] <= 300.0)) | (pfe["period"] >= 5))
    ].copy()
    pfe_late = pfe_late.merge(g_meta, on="gameId", how="left")
    pfe_late["defTricode"] = np.where(
        pfe_late["teamId"] == pfe_late["homeTeamId"],
        pfe_late["awayTricode"],
        pfe_late["homeTricode"],
    )
    pfe_late["isRim"] = ((pfe_late["is3PT"] == 0) & (pfe_late["shotDistance"] <= 4.5)).astype(int)
    hist_shots = pfe_late[["gameId", "seasonYear", "defTricode", "is3PT", "isRim", "made"]].dropna(subset=["defTricode"])

    # 2. 2026-27 live sample shots
    live_path = RAW_DIR / "pbp_2026_27_live_sample.parquet"
    if not live_path.exists():
        return hist_shots

    live = pd.read_parquet(
        live_path,
        columns=["gameId", "period", "clock", "teamId", "actionType", "subType", "shotDistance", "shotResult", "isFieldGoal"],
    )
    live["gameId"] = live["gameId"].astype(str).str.zfill(10)
    # Parse PTxxMxx.xxS clock
    ext = live["clock"].astype(str).str.extract(r"PT(\d+)M(\d+(?:\.\d+)?)S")
    live["clockSeconds"] = pd.to_numeric(ext[0], errors="coerce").fillna(0.0) * 60.0 + pd.to_numeric(ext[1], errors="coerce").fillna(0.0)
    live["isFG"] = pd.to_numeric(live["isFieldGoal"], errors="coerce").fillna(0).astype(int)
    live_late = live[
        (live["isFG"] == 1)
        & (((live["period"] == 4) & (live["clockSeconds"] <= 300.0)) | (live["period"] >= 5))
    ].copy()
    if live_late.empty:
        return hist_shots

    live_late = live_late.merge(g_meta, on="gameId", how="left")
    live_late["defTricode"] = np.where(
        live_late["teamId"] == live_late["homeTeamId"],
        live_late["awayTricode"],
        live_late["homeTricode"],
    )
    act = live_late["actionType"].fillna("").astype(str).str.lower()
    sub = live_late["subType"].fillna("").astype(str).str.lower()
    sdist = pd.to_numeric(live_late["shotDistance"], errors="coerce").fillna(99.0)
    live_late["seasonYear"] = "2026-27"
    live_late["is3PT"] = (act == "3pt").astype(int)
    live_late["isRim"] = ((act == "2pt") & (sub.isin(["layup", "dunk"]) | (sdist <= 4.5))).astype(int)
    live_late["made"] = (live_late["shotResult"].fillna("").astype(str) == "Made").astype(int)
    live_shots = live_late[["gameId", "seasonYear", "defTricode", "is3PT", "isRim", "made"]].dropna(subset=["defTricode"])

    return pd.concat([hist_shots, live_shots], ignore_index=True)


def _compute_closing_lineups(
    stints_df: pd.DataFrame,
    player_stints_df: pd.DataFrame,
    profiles_df: pd.DataFrame,
    meta_df: pd.DataFrame,
) -> pd.DataFrame:
    """Identify weakest closing 5-man lineups and closing players per (seasonYear, teamTricode)."""
    name_map = profiles_df.drop_duplicates("playerId").set_index("playerId")["playerName"].to_dict()
    tmap = _build_team_id_map(meta_df)

    s_cl = stints_df[
        (stints_df["period"] == 4)
        & (stints_df["startClock"] <= 300.0)
        & ((stints_df["homeScoreStart"] - stints_df["awayScoreStart"]).abs() <= 15)
    ].copy()

    h = s_cl[["seasonYear", "homeTricode", "homeLineup", "possessions", "homeNetPts"]].rename(
        columns={"homeTricode": "teamTricode", "homeLineup": "lineup", "homeNetPts": "netPts"}
    )
    a = s_cl[["seasonYear", "awayTricode", "awayLineup", "possessions", "homeNetPts"]].rename(
        columns={"awayTricode": "teamTricode", "awayLineup": "lineup"}
    )
    a["netPts"] = -a["homeNetPts"]
    cl_all = pd.concat([h, a[["seasonYear", "teamTricode", "lineup", "possessions", "netPts"]]], ignore_index=True)

    # Also build 'ALL' (combined 2023-26) closing lineups
    cl_multi = cl_all.copy()
    cl_multi["seasonYear"] = "ALL"
    cl_comb = pd.concat([cl_all, cl_multi], ignore_index=True)

    lu_agg = cl_comb.groupby(["seasonYear", "teamTricode", "lineup"], as_index=False)[["possessions", "netPts"]].sum()
    # Empirical-Bayes shrinkage toward 0 NetRtg with prior weight 30 possessions
    lu_agg["shrunkNetRtg"] = lu_agg["netPts"] * 100.0 / (lu_agg["possessions"] + 30.0)
    lu_agg["rawNetRtg"] = lu_agg["netPts"] * 100.0 / lu_agg["possessions"].clip(lower=1)

    # Closing individual players from player_stints
    ps_cl = player_stints_df[
        (player_stints_df["period"] == 4)
        & (player_stints_df["startClock"] <= 300.0)
        & (player_stints_df["teamMarginStart"].abs() <= 15)
    ].copy()
    ps_cl["teamTricode"] = ps_cl["teamId"].map(tmap)
    ps_cl = ps_cl.dropna(subset=["teamTricode"])
    ps_multi = ps_cl.copy()
    ps_multi["seasonYear"] = "ALL"
    ps_comb = pd.concat([ps_cl, ps_multi], ignore_index=True)

    p_agg = ps_comb.groupby(["seasonYear", "teamTricode", "playerId"], as_index=False)[["possessions", "plusMinus"]].sum()
    p_agg["shrunkNetRtg"] = p_agg["plusMinus"] * 100.0 / (p_agg["possessions"] + 45.0)

    rows = []
    for (sy, team), grp in lu_agg.groupby(["seasonYear", "teamTricode"]):
        min_poss = 30 if sy == "ALL" else 18
        cand = grp[grp["possessions"] >= min_poss]
        if cand.empty:
            cand = grp.sort_values("possessions", ascending=False).head(3)
        worst = cand.sort_values("shrunkNetRtg", ascending=True).iloc[0]
        pids = [int(x) for x in str(worst["lineup"]).split("|")]
        lu_names = ", ".join(name_map.get(p, str(p)) for p in pids)
        lu_str = f"{lu_names} ({worst['rawNetRtg']:+.1f} NetRtg, {int(worst['possessions'])} poss)"

        p_sub = p_agg[(p_agg["seasonYear"] == sy) & (p_agg["teamTricode"] == team)]
        p_min = 60 if sy == "ALL" else 35
        p_cand = p_sub[p_sub["possessions"] >= p_min]
        if p_cand.empty:
            p_cand = p_sub.sort_values("possessions", ascending=False).head(5)
        worst_ps = p_cand.sort_values("shrunkNetRtg", ascending=True).head(3)
        p_str = "; ".join(
            f"{name_map.get(int(r['playerId']), str(r['playerId']))} ({r['shrunkNetRtg']:+.1f})"
            for _, r in worst_ps.iterrows()
        )
        rows.append(
            {
                "seasonYear": sy,
                "teamTricode": team,
                "worstClosingLineup": lu_str,
                "worstClosingLineupNetRtg": round(float(worst["shrunkNetRtg"]), 2),
                "worstClosingPlayers": p_str,
            }
        )

    out = pd.DataFrame(rows)
    # Provide 2025-26 closing lineup fallback for 2026-27 (live sample has no stints parquet yet)
    fallback_25 = out[out["seasonYear"] == "2025-26"].copy()
    fallback_25["seasonYear"] = "2026-27"
    fallback_25["worstClosingLineup"] = fallback_25["worstClosingLineup"] + " [2025-26 baseline]"
    return pd.concat([out, fallback_25], ignore_index=True)


def build_team_endgame_vulnerabilities(save: bool = True) -> pd.DataFrame:
    """Build opponent-specific late-game comeback vulnerability profiles per team & season."""
    cp = pd.read_parquet(PROCESSED_DIR / "clutch_possessions.parquet")
    meta_df = pd.read_parquet(PROCESSED_DIR / "games_metadata.parquet")
    stints_df = pd.read_parquet(PROCESSED_DIR / "stints.parquet")
    player_stints_df = pd.read_parquet(PROCESSED_DIR / "player_stints.parquet")
    profiles_df = pd.read_parquet(PROCESSED_DIR / "player_profiles.parquet")

    cp["seasonYear"] = cp["season"].str.split("_").str[0]
    cp["recencyW"] = cp["seasonYear"].map(SEASON_RECENCY_WEIGHTS).fillna(1.0)

    # Competitive late-game filter (absMarginStart <= 15) for rate stats
    comp = cp[cp["absMarginStart"] <= 15].copy()

    # Shot-level late-game 3PT & Rim defense
    shots = _extract_late_game_shots(meta_df)
    shots["recencyW"] = shots["seasonYear"].map(SEASON_RECENCY_WEIGHTS).fillna(1.0)

    # Lead blown & comeback win rate from first Q4 clutch possession (entering last 5:00)
    q4_first = (
        cp[cp["period"] == 4]
        .sort_values(["gameId", "startClock"], ascending=[True, False])
        .groupby("gameId", as_index=False)
        .first()
    )
    q4_first["recencyW"] = q4_first["seasonYear"].map(SEASON_RECENCY_WEIGHTS).fillna(1.0)

    # Stack game perspectives for leads up >= 5 and trailing >= 5
    up_off = q4_first[q4_first["marginOffStart"] >= 5][
        ["gameId", "seasonYear", "recencyW", "offTricode", "marginOffStart", "offWon"]
    ].rename(columns={"offTricode": "teamTricode", "marginOffStart": "marginStart", "offWon": "won"})
    up_def = q4_first[q4_first["marginOffStart"] <= -5][
        ["gameId", "seasonYear", "recencyW", "defTricode", "marginOffStart", "offWon"]
    ].rename(columns={"defTricode": "teamTricode"})
    up_def["marginStart"] = -up_def["marginOffStart"]
    up_def["won"] = 1 - up_def["offWon"]
    up5 = pd.concat([up_off, up_def[["gameId", "seasonYear", "recencyW", "teamTricode", "marginStart", "won"]]], ignore_index=True)
    up5["blown"] = 1 - up5["won"]

    dn_off = q4_first[q4_first["marginOffStart"] <= -5][
        ["gameId", "seasonYear", "recencyW", "offTricode", "offWon"]
    ].rename(columns={"offTricode": "teamTricode", "offWon": "won"})
    dn_def = q4_first[q4_first["marginOffStart"] >= 5][
        ["gameId", "seasonYear", "recencyW", "defTricode", "offWon"]
    ].rename(columns={"defTricode": "teamTricode"})
    dn_def["won"] = 1 - dn_def["offWon"]
    dn5 = pd.concat([dn_off, dn_def[["gameId", "seasonYear", "recencyW", "teamTricode", "won"]]], ignore_index=True)

    closing_df = _compute_closing_lineups(stints_df, player_stints_df, profiles_df, meta_df)
    closing_idx = closing_df.set_index(["seasonYear", "teamTricode"]).to_dict("index")

    teams = sorted(cp["offTricode"].dropna().unique().tolist())
    seasons = sorted(cp["seasonYear"].dropna().unique().tolist()) + ["ALL"]

    # League baselines for empirical Bayes shrinkage
    lg_3p = float(shots[shots["is3PT"] == 1]["made"].mean())
    lg_rim = float(shots[shots["isRim"] == 1]["made"].mean())
    lg_ft = float(comp["ftMade"].sum() / max(1, comp["ftAtt"].sum()))
    lg_blown = float(up5["blown"].mean())

    records = []
    for sy in seasons:
        is_all = sy == "ALL"
        c_sub = comp if is_all else comp[comp["seasonYear"] == sy]
        s_sub = shots if is_all else shots[shots["seasonYear"] == sy]
        u_sub = up5 if is_all else up5[up5["seasonYear"] == sy]
        d_sub = dn5 if is_all else dn5[dn5["seasonYear"] == sy]

        for team in teams:
            off = c_sub[c_sub["offTricode"] == team]
            dfn = c_sub[c_sub["defTricode"] == team]

            w_off = off["recencyW"].to_numpy() if is_all else np.ones(len(off))
            w_def = dfn["recencyW"].to_numpy() if is_all else np.ones(len(dfn))

            n_off = int(len(off))
            n_def = int(len(dfn))
            w_off_sum = float(w_off.sum()) if n_off > 0 else 1.0
            w_def_sum = float(w_def.sum()) if n_def > 0 else 1.0

            off_pts_w = float((off["pointsOff"].to_numpy() * w_off).sum()) if n_off > 0 else 0.0
            def_pts_w = float((dfn["pointsOff"].to_numpy() * w_def).sum()) if n_def > 0 else 0.0
            clutch_ortg = 100.0 * off_pts_w / w_off_sum
            clutch_drtg = 100.0 * def_pts_w / w_def_sum
            clutch_net = clutch_ortg - clutch_drtg
            shrunk_clutch_net = clutch_net * (min(n_off, n_def) / (min(n_off, n_def) + 120.0))

            tov_rate = float((off["hadTOV"].to_numpy() * w_off).sum() / w_off_sum) if n_off > 0 else 0.13
            live_tov_rate = float((off["hadLiveTOV"].to_numpy() * w_off).sum() / w_off_sum) if n_off > 0 else 0.075
            steal_rate = float((off["hadStealAgainst"].to_numpy() * w_off).sum() / w_off_sum) if n_off > 0 else 0.075

            ft_att_raw = int(off["ftAtt"].sum())
            ft_made_raw = int(off["ftMade"].sum())
            ft_att_w = float((off["ftAtt"].to_numpy() * w_off).sum()) if n_off > 0 else 0.0
            ft_made_w = float((off["ftMade"].to_numpy() * w_off).sum()) if n_off > 0 else 0.0
            raw_ft_pct = ft_made_w / ft_att_w if ft_att_w > 0 else lg_ft
            shrunk_ft_pct = (ft_made_w + 25.0 * lg_ft) / (ft_att_w + 25.0)

            ts_shots = s_sub[s_sub["defTricode"] == team]
            s3 = ts_shots[ts_shots["is3PT"] == 1]
            srim = ts_shots[ts_shots["isRim"] == 1]

            w_3 = s3["recencyW"].to_numpy() if is_all else np.ones(len(s3))
            w_rim = srim["recencyW"].to_numpy() if is_all else np.ones(len(srim))
            att_3 = int(len(s3))
            att_rim = int(len(srim))
            w3_sum = float(w_3.sum()) if att_3 > 0 else 0.0
            m3_w = float((s3["made"].to_numpy() * w_3).sum()) if att_3 > 0 else 0.0
            raw_3p_allowed = m3_w / w3_sum if w3_sum > 0 else lg_3p
            shrunk_3p_allowed = (m3_w + 40.0 * lg_3p) / (w3_sum + 40.0)

            wrim_sum = float(w_rim.sum()) if att_rim > 0 else 0.0
            mrim_w = float((srim["made"].to_numpy() * w_rim).sum()) if att_rim > 0 else 0.0
            raw_rim_allowed = mrim_w / wrim_sum if wrim_sum > 0 else lg_rim
            shrunk_rim_allowed = (mrim_w + 35.0 * lg_rim) / (wrim_sum + 35.0)

            tu = u_sub[u_sub["teamTricode"] == team]
            lead_up5_n = int(len(tu))
            lead_blown_n = int(tu["blown"].sum())
            w_u = tu["recencyW"].to_numpy() if is_all else np.ones(lead_up5_n)
            wu_sum = float(w_u.sum()) if lead_up5_n > 0 else 0.0
            blown_w = float((tu["blown"].to_numpy() * w_u).sum()) if lead_up5_n > 0 else 0.0
            raw_blown_rate = blown_w / wu_sum if wu_sum > 0 else lg_blown
            shrunk_blown_rate = (blown_w + 12.0 * lg_blown) / (wu_sum + 12.0)

            tu_close = tu[(tu["marginStart"] >= 5) & (tu["marginStart"] <= 15)]
            close_up5_n = int(len(tu_close))
            close_blown_rate = float(tu_close["blown"].mean()) if close_up5_n > 0 else raw_blown_rate

            td = d_sub[d_sub["teamTricode"] == team]
            trail5_n = int(len(td))
            cb_win_n = int(td["won"].sum())
            cb_win_rate = float(cb_win_n / trail5_n) if trail5_n > 0 else lg_blown

            cl_info = closing_idx.get(
                (sy, team),
                {
                    "worstClosingLineup": "N/A",
                    "worstClosingLineupNetRtg": 0.0,
                    "worstClosingPlayers": "N/A",
                },
            )

            records.append(
                {
                    "teamTricode": team,
                    "seasonYear": sy,
                    "lateOffPoss": n_off,
                    "lateDefPoss": n_def,
                    "clutchOffRating": round(clutch_ortg, 2),
                    "clutchDefRating": round(clutch_drtg, 2),
                    "clutchNetRating": round(clutch_net, 2),
                    "shrunkClutchNetRating": round(shrunk_clutch_net, 2),
                    "lateTovRate": round(tov_rate, 4),
                    "lateLiveTovRate": round(live_tov_rate, 4),
                    "lateStealAgainstRate": round(steal_rate, 4),
                    "oppLate3pAtt": att_3,
                    "rawOppLate3pPctAllowed": round(raw_3p_allowed, 4),
                    "oppLate3pPctAllowed": round(shrunk_3p_allowed, 4),
                    "oppLateRimAtt": att_rim,
                    "rawOppLateRimPctAllowed": round(raw_rim_allowed, 4),
                    "oppLateRimPctAllowed": round(shrunk_rim_allowed, 4),
                    "lateFtAtt": ft_att_raw,
                    "rawLateFtPct": round(raw_ft_pct, 4),
                    "lateFtPct": round(shrunk_ft_pct, 4),
                    "leadUp5Games": lead_up5_n,
                    "leadBlownCount": lead_blown_n,
                    "leadBlownRate": round(raw_blown_rate, 4),
                    "shrunkLeadBlownRate": round(shrunk_blown_rate, 4),
                    "closeLeadUp5to15Games": close_up5_n,
                    "closeLeadBlownRate": round(close_blown_rate, 4),
                    "comebackTrail5Games": trail5_n,
                    "comebackWinCount": cb_win_n,
                    "comebackWinRate": round(cb_win_rate, 4),
                    "worstClosingLineup": cl_info["worstClosingLineup"],
                    "worstClosingLineupNetRtg": float(cl_info["worstClosingLineupNetRtg"]),
                    "worstClosingPlayers": cl_info["worstClosingPlayers"],
                }
            )

    df = pd.DataFrame(records)

    # Compute within-season standardized composite vulnerabilityScore (0-100) and tactical attack calls
    def _z(s: pd.Series) -> pd.Series:
        sd = float(s.std(ddof=0))
        return (s - float(s.mean())) / (sd if sd > 1e-9 else 1.0)

    scored_frames = []
    for sy, grp in df.groupby("seasonYear", sort=False):
        g = grp.copy()
        z_tov = 0.55 * _z(g["lateTovRate"]) + 0.45 * _z(g["lateLiveTovRate"])
        z_3p = _z(g["oppLate3pPctAllowed"])
        z_rim = _z(g["oppLateRimPctAllowed"])
        z_ft = _z(-g["lateFtPct"])
        z_blown = _z(g["shrunkLeadBlownRate"])
        z_net = _z(-g["shrunkClutchNetRating"])

        raw_score = (
            0.22 * z_tov
            + 0.18 * z_3p
            + 0.18 * z_rim
            + 0.12 * z_ft
            + 0.15 * z_blown
            + 0.15 * z_net
        )
        # Logistic / linear map onto 15..95 scale centered at 50
        g["vulnerabilityScore"] = (50.0 + 18.0 * raw_score).clip(5.0, 98.0).round(1)
        g["vulnerabilityTier"] = np.where(
            g["vulnerabilityScore"] >= 62.0,
            "High Vulnerability",
            np.where(g["vulnerabilityScore"] >= 42.0, "Moderate Vulnerability", "Elite Closer / Low Vulnerability"),
        )

        # Pick top tactical vulnerabilities per team
        tactics_primary = []
        tactics_list = []
        summaries = []
        for idx, r in g.iterrows():
            scores_map = [
                (
                    float(z_tov.loc[idx]),
                    "Press / Trap Ball-Handlers",
                    f"Press / Trap Ball-Handlers ({r['lateTovRate']:.1%} late TOV, {r['lateStealAgainstRate']:.1%} steals against)",
                ),
                (
                    float(z_3p.loc[idx]),
                    "Hunt Perimeter 3s",
                    f"Hunt Perimeter 3s ({r['oppLate3pPctAllowed']:.1%} late 3P% allowed)",
                ),
                (
                    float(z_rim.loc[idx]),
                    "Attack Rim",
                    f"Attack Rim ({r['oppLateRimPctAllowed']:.1%} late rim FG% allowed)",
                ),
                (
                    float(z_ft.loc[idx]),
                    "Intentional Foul Weak FT",
                    f"Intentional Foul Weak FT ({r['lateFtPct']:.1%} late FT%)",
                ),
            ]
            scores_map.sort(key=lambda x: x[0], reverse=True)
            tactics_primary.append(scores_map[0][1])
            picked = [item[2] for item in scores_map[:2] if item[0] > -0.25] or [scores_map[0][2]]
            tactics_list.append("; ".join(picked))
            summaries.append(
                f"{r['teamTricode']} ({sy}): Vuln {r['vulnerabilityScore']:.0f}/100 | "
                f"Primary Attack: {scores_map[0][1]} | "
                f"Clutch NetRtg {r['clutchNetRating']:+.1f}, Lead-Blown {r['leadBlownRate']:.1%} | "
                f"Target Closing Players: {r['worstClosingPlayers']}"
            )

        g["primaryAttackTactic"] = tactics_primary
        g["tacticalAttackRecommendations"] = tactics_list
        g["vulnerabilitySummary"] = summaries
        scored_frames.append(g)

    out = pd.concat(scored_frames, ignore_index=True).sort_values(["seasonYear", "vulnerabilityScore"], ascending=[True, False]).reset_index(drop=True)

    if save:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        out.to_parquet(PROCESSED_DIR / "team_endgame_vulnerabilities.parquet", index=False)
    return out


def _detect_quarter_rest_window(curve: np.ndarray) -> tuple[int, int, float]:
    """Find contiguous 2-6 minute star-resting window [start_bin, end_bin) in 0..12."""
    peak_i = int(np.argmax(curve))
    peak_v = float(curve[peak_i])
    if peak_v < 0.18:
        sums = [float(curve[i] + curve[i + 1]) for i in range(11)]
        s = int(np.argmax(sums))
        return s, s + 2, float(np.mean(curve[s : s + 2]))

    thr = max(0.22, 0.65 * peak_v)
    s = peak_i
    e = peak_i + 1
    while s > 0 and curve[s - 1] >= thr and (e - (s - 1)) < 6:
        s -= 1
    while e < 12 and curve[e] >= thr and (e + 1 - s) < 6:
        e += 1
    if e - s == 1:
        if s > 0 and (e == 12 or curve[s - 1] >= curve[e]):
            s -= 1
        elif e < 12:
            e += 1
    return s, e, float(np.mean(curve[s:e]))


def build_team_rotation_windows(save: bool = True) -> pd.DataFrame:
    """Build quarter-minute star-resting rotation timing profiles from stints and player_stints."""
    profiles_df = pd.read_parquet(PROCESSED_DIR / "player_profiles.parquet")
    stints_df = pd.read_parquet(PROCESSED_DIR / "stints.parquet")
    # Also read player_stints to confirm game-level star participation & quarter minutes
    pstints_df = pd.read_parquet(
        PROCESSED_DIR / "player_stints.parquet",
        columns=["seasonYear", "gameId", "teamId", "playerId", "period"],
    )

    stars = profiles_df[profiles_df["isStar"]].copy()
    prim = stars.sort_values(["seasonYear", "teamId", "teamStarRank"]).groupby(["seasonYear", "teamId"]).first().reset_index()

    star_keys = set(zip(stars["seasonYear"], stars["playerId"]))
    prim_keys = set(zip(prim["seasonYear"], prim["playerId"]))

    # Star names per (seasonYear, teamTricode)
    star_names_map: dict[tuple[str, str], str] = {}
    prim_name_map: dict[tuple[str, str], str] = {}
    for (sy, team), grp in stars.sort_values("teamStarRank").groupby(["seasonYear", "teamTricode"]):
        star_names_map[(sy, team)] = ", ".join(grp["playerName"].astype(str).tolist())
        prim_name_map[(sy, team)] = str(grp.iloc[0]["playerName"])

    # Confirm star presence per game via player_stints
    ps_star_mask = [((sy, pid) in star_keys) for sy, pid in zip(pstints_df["seasonYear"], pstints_df["playerId"])]
    ps_active_games = set(
        zip(
            pstints_df.loc[ps_star_mask, "seasonYear"],
            pstints_df.loc[ps_star_mask, "gameId"],
            pstints_df.loc[ps_star_mask, "teamId"],
        )
    )

    st_q = stints_df[stints_df["period"].isin([1, 2, 3, 4])].copy()

    def _count_lineup_stars(sy_col: pd.Series, lu_col: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        n = len(sy_col)
        all_cnt = np.zeros(n, dtype=np.int32)
        prim_on = np.zeros(n, dtype=np.int32)
        for idx, (sy, lu) in enumerate(zip(sy_col, lu_col)):
            c = 0
            p_flag = 0
            for tok in lu.split("|"):
                pid = int(tok)
                if (sy, pid) in star_keys:
                    c += 1
                if (sy, pid) in prim_keys:
                    p_flag = 1
            all_cnt[idx] = c
            prim_on[idx] = p_flag
        return all_cnt, prim_on

    st_q["homeStarsOn"], st_q["homePrimOn"] = _count_lineup_stars(st_q["seasonYear"], st_q["homeLineup"])
    st_q["awayStarsOn"], st_q["awayPrimOn"] = _count_lineup_stars(st_q["seasonYear"], st_q["awayLineup"])

    h = st_q[
        ["seasonYear", "gameId", "period", "startClock", "endClock", "possessions", "homeNetPts", "homeTeamId", "homeTricode", "homeStarsOn", "homePrimOn", "homeScoreStart", "awayScoreStart"]
    ].rename(
        columns={"homeTeamId": "teamId", "homeTricode": "teamTricode", "homeStarsOn": "starsOn", "homePrimOn": "primOn", "homeNetPts": "netPts"}
    )
    h["absMargin"] = (h["homeScoreStart"] - h["awayScoreStart"]).abs()

    a = st_q[
        ["seasonYear", "gameId", "period", "startClock", "endClock", "possessions", "homeNetPts", "awayTeamId", "awayTricode", "awayStarsOn", "awayPrimOn", "homeScoreStart", "awayScoreStart"]
    ].rename(
        columns={"awayTeamId": "teamId", "awayTricode": "teamTricode", "awayStarsOn": "starsOn", "awayPrimOn": "primOn"}
    )
    a["netPts"] = -a["homeNetPts"]
    a["absMargin"] = (a["homeScoreStart"] - a["awayScoreStart"]).abs()

    team_st = pd.concat(
        [
            h[["seasonYear", "gameId", "teamId", "teamTricode", "period", "startClock", "endClock", "possessions", "netPts", "starsOn", "primOn", "absMargin"]],
            a[["seasonYear", "gameId", "teamId", "teamTricode", "period", "startClock", "endClock", "possessions", "netPts", "starsOn", "primOn", "absMargin"]],
        ],
        ignore_index=True,
    )

    # Filter to games where at least 1 star played and competitive game states (avoid garbage time Q4 blowouts)
    active_flag = np.array(
        [((sy, gid, tid) in ps_active_games) for sy, gid, tid in zip(team_st["seasonYear"], team_st["gameId"], team_st["teamId"])],
        dtype=bool,
    )
    comp_mask = ((team_st["period"] <= 3) & (team_st["absMargin"] <= 18)) | ((team_st["period"] == 4) & (team_st["absMargin"] <= 12))
    team_st = team_st[active_flag & comp_mask].copy()

    # Check whether primary star played in each game
    g_prim = team_st.groupby(["seasonYear", "gameId", "teamTricode"], as_index=False)["primOn"].max().rename(
        columns={"primOn": "primPlayedGame"}
    )
    team_st = team_st.merge(g_prim, on=["seasonYear", "gameId", "teamTricode"], how="left")
    team_st["recencyW"] = team_st["seasonYear"].map(SEASON_RECENCY_WEIGHTS).fillna(1.0)

    # Duplicate rows for 'ALL' recency-weighted season summary
    team_st_all = team_st.copy()
    team_st_all["seasonYear"] = "ALL"
    comb_st = pd.concat([team_st, team_st_all], ignore_index=True)
    # Use weight=1.0 for individual seasons, recencyW for 'ALL'
    comb_st["w"] = np.where(comb_st["seasonYear"] == "ALL", comb_st["recencyW"], 1.0)

    # 1. Compute season-level and quarter-level star-on vs non-star Net Rating gaps
    comb_st["wPoss"] = comb_st["possessions"] * comb_st["w"]
    comb_st["wNet"] = comb_st["netPts"] * comb_st["w"]

    on_s = comb_st[comb_st["starsOn"] > 0].groupby(["seasonYear", "teamTricode"], as_index=False)[["wPoss", "wNet"]].sum()
    off_s = comb_st[comb_st["starsOn"] == 0].groupby(["seasonYear", "teamTricode"], as_index=False)[["wPoss", "wNet", "possessions"]].sum()
    net_s = on_s.merge(off_s, on=["seasonYear", "teamTricode"], suffixes=("_on", "_off"), how="outer").fillna(0.0)
    net_s["starOnNetRating"] = net_s["wNet_on"] * 100.0 / net_s["wPoss_on"].clip(lower=1.0)
    net_s["nonStarNetRating"] = net_s["wNet_off"] * 100.0 / net_s["wPoss_off"].clip(lower=1.0)
    net_s["nonStarNetRatingGap"] = net_s["nonStarNetRating"] - net_s["starOnNetRating"]
    net_s_map = net_s.set_index(["seasonYear", "teamTricode"]).to_dict("index")

    on_q = comb_st[comb_st["starsOn"] > 0].groupby(["seasonYear", "teamTricode", "period"], as_index=False)[["wPoss", "wNet"]].sum()
    off_q = comb_st[comb_st["starsOn"] == 0].groupby(["seasonYear", "teamTricode", "period"], as_index=False)[["wPoss", "wNet", "possessions"]].sum()
    net_q = on_q.merge(off_q, on=["seasonYear", "teamTricode", "period"], suffixes=("_on", "_off"), how="outer").fillna(0.0)
    net_q_map = net_q.set_index(["seasonYear", "teamTricode", "period"]).to_dict("index")

    # 2. Bucket into 1-minute elapsed bins (0..11) for Q1..Q4
    es = (720.0 - comb_st["startClock"].to_numpy()).clip(0.0, 720.0)
    ee = (720.0 - comb_st["endClock"].to_numpy()).clip(0.0, 720.0)
    w_arr = comb_st["w"].to_numpy()
    z_all = (comb_st["starsOn"].to_numpy() == 0).astype(float)
    z_prim = ((comb_st["primOn"].to_numpy() == 0) & (comb_st["primPlayedGame"].to_numpy() > 0)).astype(float)
    prim_elig = (comb_st["primPlayedGame"].to_numpy() > 0).astype(float)
    stars_on_arr = comb_st["starsOn"].to_numpy().astype(float)

    sy_arr = comb_st["seasonYear"].to_numpy()
    tm_arr = comb_st["teamTricode"].to_numpy()
    per_arr = comb_st["period"].to_numpy()

    bin_chunks = []
    for b in range(12):
        ov = np.maximum(0.0, np.minimum(ee, (b + 1) * 60.0) - np.maximum(es, b * 60.0))
        m = ov > 0
        ov_m = ov[m]
        w_m = w_arr[m]
        bin_chunks.append(
            pd.DataFrame(
                {
                    "seasonYear": sy_arr[m],
                    "teamTricode": tm_arr[m],
                    "period": per_arr[m],
                    "binIdx": b,
                    "rawSec": ov_m,
                    "wSec": ov_m * w_m,
                    "wAllOffSec": ov_m * w_m * z_all[m],
                    "wPrimEligSec": ov_m * w_m * prim_elig[m],
                    "wPrimOffSec": ov_m * w_m * z_prim[m],
                    "wStarsSumSec": ov_m * w_m * stars_on_arr[m],
                }
            )
        )

    bdf = (
        pd.concat(bin_chunks, ignore_index=True)
        .groupby(["seasonYear", "teamTricode", "period", "binIdx"], as_index=False)
        .sum()
    )
    bdf["starOffPct"] = (bdf["wAllOffSec"] / bdf["wSec"].clip(lower=1e-6)).clip(0.0, 1.0)
    bdf["primaryStarOffPct"] = (bdf["wPrimOffSec"] / bdf["wPrimEligSec"].clip(lower=1e-6)).clip(0.0, 1.0)
    bdf["avgStarsOn"] = bdf["wStarsSumSec"] / bdf["wSec"].clip(lower=1e-6)
    bdf["sampleMinutes"] = bdf["rawSec"] / 60.0

    # Ensure every (seasonYear, teamTricode, period, binIdx) grid point exists and annotate primary windows
    out_rows = []
    all_teams = sorted(bdf["teamTricode"].unique().tolist())
    all_seasons = ROTATION_SEASONS + ["ALL"]

    for sy in all_seasons:
        latest_sy = "2025-26" if sy == "ALL" else sy
        for team in all_teams:
            t_sub = bdf[(bdf["seasonYear"] == sy) & (bdf["teamTricode"] == team)]
            # Decide whether team uses All Stars Off or Primary Star Off (for 3-star stagger teams)
            max_all_off = float(t_sub["starOffPct"].max()) if not t_sub.empty else 0.0
            use_prim = max_all_off < 0.25
            win_metric = "Primary Star Off" if use_prim else "All Stars Off"
            curve_col = "primaryStarOffPct" if use_prim else "starOffPct"

            s_net = net_s_map.get((sy, team), {"starOnNetRating": 0.0, "nonStarNetRating": 0.0, "nonStarNetRatingGap": 0.0, "possessions": 0})
            s_names = star_names_map.get((latest_sy, team), "Team Stars")
            p_name = prim_name_map.get((latest_sy, team), "Primary Star")

            for q in [1, 2, 3, 4]:
                q_sub = t_sub[t_sub["period"] == q].set_index("binIdx")
                curve = np.array([float(q_sub.loc[b, curve_col]) if b in q_sub.index else 0.0 for b in range(12)])
                s_bin, e_bin, w_avg = _detect_quarter_rest_window(curve)

                rest_start_clk = float(720 - s_bin * 60)
                rest_end_clk = float(720 - e_bin * 60)
                clk_win_start = _fmt_clock_mmss(rest_start_clk)
                clk_win_end = _fmt_clock_mmss(rest_end_clk)

                nq = net_q_map.get((sy, team, q))
                if nq and nq.get("possessions", 0) >= 40 and nq.get("wPoss_on", 0) > 0:
                    q_gap = (nq["wNet_off"] * 100.0 / nq["wPoss_off"]) - (nq["wNet_on"] * 100.0 / nq["wPoss_on"])
                else:
                    q_gap = float(s_net["nonStarNetRatingGap"])

                for b in range(12):
                    r = q_sub.loc[b] if b in q_sub.index else None
                    c_hi = float(720 - b * 60)
                    c_lo = float(720 - (b + 1) * 60)
                    out_rows.append(
                        {
                            "teamTricode": team,
                            "seasonYear": sy,
                            "period": int(q),
                            "binIdx": int(b),
                            "elapsedStartMin": float(b),
                            "elapsedEndMin": float(b + 1),
                            "clockStartSec": c_hi,
                            "clockEndSec": c_lo,
                            "clockBinLabel": f"{_fmt_clock_mmss(c_hi)}–{_fmt_clock_mmss(c_lo)}",
                            "starOffPct": round(float(r["starOffPct"]) if r is not None else 0.0, 4),
                            "primaryStarOffPct": round(float(r["primaryStarOffPct"]) if r is not None else 0.0, 4),
                            "avgStarsOn": round(float(r["avgStarsOn"]) if r is not None else 0.0, 3),
                            "sampleMinutes": round(float(r["sampleMinutes"]) if r is not None else 0.0, 1),
                            "isPrimaryRestWindow": bool(s_bin <= b < e_bin),
                            "primaryWindowMetric": win_metric,
                            "restStartElapsedMin": float(s_bin),
                            "restEndElapsedMin": float(e_bin),
                            "restStartClockSec": rest_start_clk,
                            "restEndClockSec": rest_end_clk,
                            "clockWindowStart": clk_win_start,
                            "clockWindowEnd": clk_win_end,
                            "windowAvgStarOffPct": round(w_avg, 4),
                            "starNames": s_names,
                            "primaryStarName": p_name,
                            "starOnNetRating": round(float(s_net["starOnNetRating"]), 2),
                            "nonStarNetRating": round(float(s_net["nonStarNetRating"]), 2),
                            "nonStarNetRatingGap": round(float(s_net["nonStarNetRatingGap"]), 2),
                            "qtrNonStarNetRatingGap": round(float(q_gap), 2),
                            "nonStarPoss": int(s_net.get("possessions", 0)),
                        }
                    )

    out = pd.DataFrame(out_rows).sort_values(["seasonYear", "teamTricode", "period", "binIdx"]).reset_index(drop=True)
    if save:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        out.to_parquet(PROCESSED_DIR / "team_rotation_windows.parquet", index=False)
    return out


def load_scouting_tables(processed_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load precomputed team_endgame_vulnerabilities and team_rotation_windows tables."""
    base = processed_dir or PROCESSED_DIR
    vuln_df = pd.read_parquet(base / "team_endgame_vulnerabilities.parquet")
    rot_df = pd.read_parquet(base / "team_rotation_windows.parquet")
    return vuln_df, rot_df


def get_team_vulnerability_card(
    vuln_df: pd.DataFrame,
    team_tricode: str,
    season_year: str | None = None,
) -> dict[str, Any]:
    """Return a structured late-game vulnerability scouting card + league ranks for one team."""
    team = str(team_tricode).strip().upper()
    req_season = season_year if season_year else "ALL"
    available_seasons = set(vuln_df["seasonYear"].astype(str).unique())
    season_used = req_season if req_season in available_seasons else "ALL"

    season_slice = vuln_df[vuln_df["seasonYear"] == season_used].copy()
    row_df = season_slice[season_slice["teamTricode"] == team]
    if row_df.empty:
        raise ValueError(f"Unknown team_tricode '{team_tricode}' in vulnerability table.")

    row = row_df.iloc[0].to_dict()
    n_teams = len(season_slice)

    # 1 = most vulnerable / worst defense / highest turnover / weakest FT
    ranks = {
        "vulnerabilityRank": int((season_slice["vulnerabilityScore"] > row["vulnerabilityScore"]).sum() + 1),
        "lateTovRank": int((season_slice["lateTovRate"] > row["lateTovRate"]).sum() + 1),
        "opp3pAllowedRank": int((season_slice["oppLate3pPctAllowed"] > row["oppLate3pPctAllowed"]).sum() + 1),
        "oppRimAllowedRank": int((season_slice["oppLateRimPctAllowed"] > row["oppLateRimPctAllowed"]).sum() + 1),
        "weakestFtRank": int((season_slice["lateFtPct"] < row["lateFtPct"]).sum() + 1),
        "leadBlownRank": int((season_slice["shrunkLeadBlownRate"] > row["shrunkLeadBlownRate"]).sum() + 1),
        "totalTeams": int(n_teams),
    }

    recs = [x.strip() for x in str(row.get("tacticalAttackRecommendations", "")).split(";") if x.strip()]
    row["seasonRequested"] = req_season
    row["seasonUsed"] = season_used
    row["smallSampleWarning"] = bool(int(row.get("lateOffPoss", 0)) < 100)
    row["leagueRanks"] = ranks
    row["recommendations"] = recs
    return row


def get_opponent_rotation_windows(
    rot_df: pd.DataFrame,
    team_tricode: str,
    season_year: str | None = None,
) -> dict[str, Any]:
    """Return 48-minute star-resting timeline DataFrame and Q1-Q4 primary rest windows for one team."""
    team = str(team_tricode).strip().upper()
    req_season = season_year if season_year else "ALL"
    available_seasons = set(rot_df["seasonYear"].astype(str).unique())

    if req_season in available_seasons:
        season_used = req_season
    elif req_season == "2026-27" and "2025-26" in available_seasons:
        season_used = "2025-26"
    else:
        season_used = "ALL" if "ALL" in available_seasons else sorted(available_seasons)[-1]

    sub = rot_df[(rot_df["teamTricode"] == team) & (rot_df["seasonYear"] == season_used)].sort_values(
        ["period", "binIdx"]
    ).copy()
    if sub.empty:
        raise ValueError(f"Unknown team_tricode '{team_tricode}' in rotation windows table.")

    sub["quarterLabel"] = "Q" + sub["period"].astype(str)
    sub["gameElapsedMin"] = (sub["period"] - 1) * 12.0 + sub["elapsedStartMin"] + 0.5

    q_windows = []
    for q in [1, 2, 3, 4]:
        qg = sub[sub["period"] == q]
        if qg.empty:
            continue
        first = qg.iloc[0]
        q_windows.append(
            {
                "period": int(q),
                "quarterLabel": f"Q{q}",
                "restStartElapsedMin": float(first["restStartElapsedMin"]),
                "restEndElapsedMin": float(first["restEndElapsedMin"]),
                "restStartClockSec": float(first["restStartClockSec"]),
                "restEndClockSec": float(first["restEndClockSec"]),
                "clockWindowStart": str(first["clockWindowStart"]),
                "clockWindowEnd": str(first["clockWindowEnd"]),
                "windowAvgStarOffPct": float(first["windowAvgStarOffPct"]),
                "primaryWindowMetric": str(first["primaryWindowMetric"]),
                "qtrNonStarNetRatingGap": float(first["qtrNonStarNetRatingGap"]),
            }
        )

    head = sub.iloc[0]
    return {
        "teamTricode": team,
        "seasonRequested": req_season,
        "seasonUsed": season_used,
        "starNames": str(head["starNames"]),
        "primaryStarName": str(head["primaryStarName"]),
        "primaryWindowMetric": str(head["primaryWindowMetric"]),
        "starOnNetRating": float(head["starOnNetRating"]),
        "nonStarNetRating": float(head["nonStarNetRating"]),
        "nonStarNetRatingGap": float(head["nonStarNetRatingGap"]),
        "nonStarPoss": int(head["nonStarPoss"]),
        "quarterWindows": q_windows,
        "timeline": sub.reset_index(drop=True),
    }


def check_upcoming_star_rest_window(
    rot_df: pd.DataFrame,
    opp_team: str,
    period: int,
    clock_sec: float,
    lookahead_sec: float = 120.0,
    season_year: str | None = None,
    min_star_off_pct: float = 0.30,
) -> dict[str, Any]:
    """Alert coach before an opponent's primary star-resting window opens so fresh scorers can be pre-staged."""
    per = int(period)
    clk = max(0.0, min(720.0, float(clock_sec)))
    look = max(0.0, float(lookahead_sec))

    info = get_opponent_rotation_windows(rot_df, opp_team, season_year=season_year)
    if per >= 5 or per < 1:
        return {
            "alert": False,
            "status": "OT_NO_SCHEDULED_REST",
            "inWindowNow": False,
            "isUpcoming": False,
            "oppTeam": info["teamTricode"],
            "period": per,
            "clockSec": clk,
            "secondsUntilWindow": None,
            "windowPeriod": None,
            "clockWindowStart": "",
            "clockWindowEnd": "",
            "expectedStarOffPct": 0.0,
            "nonStarNetRatingGap": info["nonStarNetRatingGap"],
            "starNames": info["starNames"],
            "primaryWindowMetric": info["primaryWindowMetric"],
            "alertMessage": f"Overtime (Q{per}): opponent stars typically play full OT.",
        }

    q_map = {w["period"]: w for w in info["quarterWindows"]}
    curr_w = q_map.get(per)

    def _qualifies(w: dict[str, Any] | None) -> bool:
        if not w:
            return False
        # Primary Star Off metric uses slightly higher bar (0.45) than All Stars Off (0.30)
        bar = max(min_star_off_pct, 0.45) if w["primaryWindowMetric"] == "Primary Star Off" else min_star_off_pct
        return float(w["windowAvgStarOffPct"]) >= bar

    # 1. Currently inside this quarter's primary rest window?
    if _qualifies(curr_w):
        s_clk = curr_w["restStartClockSec"]
        e_clk = curr_w["restEndClockSec"]
        if e_clk <= clk <= s_clk:
            rem_win = clk - e_clk
            msg = (
                f"STAR-RESTING WINDOW OPEN NOW: {info['teamTricode']} ({info['starNames']}) "
                f"typical Q{per} {curr_w['clockWindowStart']}–{curr_w['clockWindowEnd']} rest window "
                f"({curr_w['windowAvgStarOffPct']:.0%} {curr_w['primaryWindowMetric'].lower()}, "
                f"{curr_w['qtrNonStarNetRatingGap']:+.1f} NetRtg gap, ~{rem_win:.0f}s left in window). Deploy fresh scorers!"
            )
            return {
                "alert": True,
                "status": "IN_WINDOW_NOW",
                "inWindowNow": True,
                "isUpcoming": False,
                "oppTeam": info["teamTricode"],
                "period": per,
                "clockSec": clk,
                "secondsUntilWindow": 0.0,
                "windowPeriod": per,
                "clockWindowStart": curr_w["clockWindowStart"],
                "clockWindowEnd": curr_w["clockWindowEnd"],
                "expectedStarOffPct": curr_w["windowAvgStarOffPct"],
                "nonStarNetRatingGap": curr_w["qtrNonStarNetRatingGap"],
                "starNames": info["starNames"],
                "primaryWindowMetric": curr_w["primaryWindowMetric"],
                "alertMessage": msg,
            }

        # 2. Opens later within this same quarter inside lookahead_sec?
        if clk > s_clk and (clk - s_clk) <= look:
            wait_sec = clk - s_clk
            msg = (
                f"PRE-STAGE FRESH SCORERS: {info['teamTricode']} ({info['starNames']}) "
                f"Q{per} star-resting window ({curr_w['clockWindowStart']}–{curr_w['clockWindowEnd']}) "
                f"opens in {wait_sec:.0f}s ({curr_w['windowAvgStarOffPct']:.0%} {curr_w['primaryWindowMetric'].lower()}, "
                f"{curr_w['qtrNonStarNetRatingGap']:+.1f} NetRtg gap)."
            )
            return {
                "alert": True,
                "status": "UPCOMING_SAME_QUARTER",
                "inWindowNow": False,
                "isUpcoming": True,
                "oppTeam": info["teamTricode"],
                "period": per,
                "clockSec": clk,
                "secondsUntilWindow": round(float(wait_sec), 1),
                "windowPeriod": per,
                "clockWindowStart": curr_w["clockWindowStart"],
                "clockWindowEnd": curr_w["clockWindowEnd"],
                "expectedStarOffPct": curr_w["windowAvgStarOffPct"],
                "nonStarNetRatingGap": curr_w["qtrNonStarNetRatingGap"],
                "starNames": info["starNames"],
                "primaryWindowMetric": curr_w["primaryWindowMetric"],
                "alertMessage": msg,
            }

    # 3. Cross-quarter lookahead (e.g. late Q1/Q3 approaching Q2/Q4 opening rest window)
    if per < 4 and clk <= look:
        next_w = q_map.get(per + 1)
        if _qualifies(next_w):
            gap_to_next_q_open = clk + (720.0 - next_w["restStartClockSec"])
            if gap_to_next_q_open <= look:
                msg = (
                    f"PRE-STAGE FRESH SCORERS (NEXT QUARTER): {info['teamTricode']} ({info['starNames']}) "
                    f"Q{per + 1} star-resting window ({next_w['clockWindowStart']}–{next_w['clockWindowEnd']}) "
                    f"opens in {gap_to_next_q_open:.0f}s ({next_w['windowAvgStarOffPct']:.0%} {next_w['primaryWindowMetric'].lower()}, "
                    f"{next_w['qtrNonStarNetRatingGap']:+.1f} NetRtg gap)."
                )
                return {
                    "alert": True,
                    "status": "UPCOMING_NEXT_QUARTER",
                    "inWindowNow": False,
                    "isUpcoming": True,
                    "oppTeam": info["teamTricode"],
                    "period": per,
                    "clockSec": clk,
                    "secondsUntilWindow": round(float(gap_to_next_q_open), 1),
                    "windowPeriod": per + 1,
                    "clockWindowStart": next_w["clockWindowStart"],
                    "clockWindowEnd": next_w["clockWindowEnd"],
                    "expectedStarOffPct": next_w["windowAvgStarOffPct"],
                    "nonStarNetRatingGap": next_w["qtrNonStarNetRatingGap"],
                    "starNames": info["starNames"],
                    "primaryWindowMetric": next_w["primaryWindowMetric"],
                    "alertMessage": msg,
                }

    # No qualifying window within lookahead
    return {
        "alert": False,
        "status": "STARS_EXPECTED_ON_COURT",
        "inWindowNow": False,
        "isUpcoming": False,
        "oppTeam": info["teamTricode"],
        "period": per,
        "clockSec": clk,
        "secondsUntilWindow": None,
        "windowPeriod": per,
        "clockWindowStart": curr_w["clockWindowStart"] if curr_w else "",
        "clockWindowEnd": curr_w["clockWindowEnd"] if curr_w else "",
        "expectedStarOffPct": curr_w["windowAvgStarOffPct"] if curr_w else 0.0,
        "nonStarNetRatingGap": info["nonStarNetRatingGap"],
        "starNames": info["starNames"],
        "primaryWindowMetric": info["primaryWindowMetric"],
        "alertMessage": f"No {info['teamTricode']} star-resting window within next {look:.0f}s (Q{per} @ {_fmt_clock_mmss(clk)}).",
    }


def build_all_opponent_scouting(save: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build both opponent scouting parquet tables and emit validation diagnostics."""
    vuln_df = build_team_endgame_vulnerabilities(save=save)
    rot_df = build_team_rotation_windows(save=save)

    vuln_all = vuln_df[vuln_df["seasonYear"] == "ALL"].sort_values("vulnerabilityScore", ascending=False)
    rot_25 = rot_df[rot_df["seasonYear"] == "2025-26"]

    vuln_size_kb = (PROCESSED_DIR / "team_endgame_vulnerabilities.parquet").stat().st_size / 1024.0 if save else 0.0
    rot_size_kb = (PROCESSED_DIR / "team_rotation_windows.parquet").stat().st_size / 1024.0 if save else 0.0

    # Correlations on ALL summary to validate composite vulnerabilityScore
    corr_blown = float(vuln_all["vulnerabilityScore"].corr(vuln_all["shrunkLeadBlownRate"]))
    corr_net = float(vuln_all["vulnerabilityScore"].corr(vuln_all["clutchNetRating"]))

    q_peaks = {}
    for q in [1, 2, 3, 4]:
        q_sub = rot_25[rot_25["period"] == q]
        q_peaks[f"Q{q}"] = {
            "meanPeakStarOffPct": round(float(q_sub.groupby("teamTricode")["windowAvgStarOffPct"].first().mean()), 4),
            "mostCommonStartClock": str(q_sub.groupby("teamTricode")["clockWindowStart"].first().mode().iloc[0]),
            "mostCommonEndClock": str(q_sub.groupby("teamTricode")["clockWindowEnd"].first().mode().iloc[0]),
        }

    validation = {
        "team_endgame_vulnerabilities_rows": int(len(vuln_df)),
        "team_endgame_vulnerabilities_size_kb": round(vuln_size_kb, 2),
        "team_rotation_windows_rows": int(len(rot_df)),
        "team_rotation_windows_size_kb": round(rot_size_kb, 2),
        "vuln_score_corr_with_lead_blown_rate": round(corr_blown, 4),
        "vuln_score_corr_with_clutch_net_rating": round(corr_net, 4),
        "top_5_most_vulnerable_teams_ALL": vuln_all.head(5)[
            ["teamTricode", "vulnerabilityScore", "primaryAttackTactic", "lateTovRate", "oppLate3pPctAllowed", "oppLateRimPctAllowed", "lateFtPct", "leadBlownRate", "clutchNetRating"]
        ].to_dict("records"),
        "top_5_most_resilient_closers_ALL": vuln_all.tail(5).sort_values("vulnerabilityScore")[
            ["teamTricode", "vulnerabilityScore", "lateTovRate", "oppLate3pPctAllowed", "oppLateRimPctAllowed", "lateFtPct", "leadBlownRate", "clutchNetRating"]
        ].to_dict("records"),
        "rotation_windows_2025_26_summary": q_peaks,
        "top_5_largest_star_off_net_gaps_2025_26": (
            rot_25.drop_duplicates("teamTricode")
            .sort_values("nonStarNetRatingGap")
            .head(5)[["teamTricode", "starNames", "starOnNetRating", "nonStarNetRating", "nonStarNetRatingGap", "primaryWindowMetric"]]
            .to_dict("records")
        ),
    }

    if save:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        with open(REPORTS_DIR / "opponent_scouting_validation.json", "w", encoding="utf-8") as f:
            json.dump(validation, f, indent=2)

    return vuln_df, rot_df, validation


if __name__ == "__main__":
    v_df, r_df, val = build_all_opponent_scouting(save=True)
    print(json.dumps(val, indent=2))
