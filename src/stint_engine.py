"""Full-game 5v5 lineup stint reconstruction and player fatigue/rest timeline engine."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import ARCHIVE_FILES, CORE_COLS, PROCESSED_DIR, RAW_DIR, infer_game_metadata, parse_clock_seconds

EXTRA_PLAYER_COLS = ["assistPersonId", "foulDrawnPersonId", "shotResult"]


def _load_archive_for_stints() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load cdnnba archives with extra actor IDs needed for 99%+ 5v5 starter inference."""
    frames = []
    wanted = set(CORE_COLS) | set(EXTRA_PLAYER_COLS)
    for season_label, filename, is_po in ARCHIVE_FILES:
        path = RAW_DIR / filename
        if not path.exists():
            continue
        df = pd.read_csv(path, usecols=lambda c: c in wanted, low_memory=False)
        df["gameId"] = df["gameId"].astype(str).str.zfill(10)
        df["season"] = season_label
        df["seasonYear"] = season_label.split("_")[0]
        df["isPlayoff"] = is_po
        df["dataSource"] = "archive_cdn"
        df["gameDate"] = df["timeActual"].astype(str).str.slice(0, 10)
        df["clockSeconds"] = parse_clock_seconds(df["clock"])
        frames.append(df)

    full = pd.concat(frames, ignore_index=True)
    full = full.sort_values(["gameId", "period", "orderNumber", "actionNumber"]).reset_index(drop=True)
    full["scoreHome"] = pd.to_numeric(full["scoreHome"], errors="coerce").groupby(full["gameId"]).ffill().fillna(0).astype(int)
    full["scoreAway"] = pd.to_numeric(full["scoreAway"], errors="coerce").groupby(full["gameId"]).ffill().fillna(0).astype(int)
    for col in ["possession", "teamId", "personId", "assistPersonId", "foulDrawnPersonId"]:
        full[col] = pd.to_numeric(full[col], errors="coerce").fillna(0).astype("int64")

    meta = infer_game_metadata(full)
    return full, meta


def _infer_period_starters(
    periods: np.ndarray,
    tids: np.ndarray,
    pids: np.ndarray,
    assists: np.ndarray,
    fouls_drawn: np.ndarray,
    acts: np.ndarray,
    subs: np.ndarray,
    poss: np.ndarray,
    start_idx: int,
    end_idx: int,
    h_id: int,
    a_id: int,
) -> dict[int, tuple[set[int], set[int]]]:
    """Infer starting 5 for home and away in each period of one game using backward induction."""
    starters_by_period: dict[int, tuple[set[int], set[int]]] = {}
    i = start_idx
    while i < end_idx:
        per = int(periods[i])
        j = i
        while j < end_idx and int(periods[j]) == per:
            j += 1

        seen_sub_in_h: set[int] = set()
        seen_sub_in_a: set[int] = set()
        st_h: set[int] = set()
        st_a: set[int] = set()

        for k in range(i, j):
            tid = int(tids[k])
            pid = int(pids[k])
            act = acts[k]
            sub = subs[k]

            if pid != 0 and tid in (h_id, a_id):
                st = st_h if tid == h_id else st_a
                seen_in = seen_sub_in_h if tid == h_id else seen_sub_in_a
                if act == "substitution":
                    if sub == "in":
                        if pid not in st:
                            seen_in.add(pid)
                    elif sub == "out":
                        if pid not in seen_in:
                            st.add(pid)
                else:
                    if pid not in seen_in:
                        st.add(pid)

            # assistPersonId always belongs to the shooting team (tid)
            apid = int(assists[k])
            if apid != 0 and tid in (h_id, a_id):
                st = st_h if tid == h_id else st_a
                seen_in = seen_sub_in_h if tid == h_id else seen_sub_in_a
                if apid not in seen_in:
                    st.add(apid)

            # foulDrawnPersonId belongs to the OTHER team on a defensive foul
            fdpid = int(fouls_drawn[k])
            if fdpid != 0 and tid in (h_id, a_id) and act == "foul" and sub != "offensive":
                other_st = st_a if tid == h_id else st_h
                other_seen = seen_sub_in_a if tid == h_id else seen_sub_in_h
                if fdpid not in other_seen:
                    other_st.add(fdpid)

        starters_by_period[per] = (st_h, st_a)
        i = j
    return starters_by_period


def build_stints_and_fatigue() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Reconstruct verified 5v5 stints, player stint fatigue logs, and shot-level fatigue events."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    pbp, meta = _load_archive_for_stints()
    meta_idx = meta.set_index("gameId")
    h_map = meta_idx["homeTeamId"].to_dict()
    a_map = meta_idx["awayTeamId"].to_dict()
    h_tri_map = meta_idx["homeTricode"].to_dict()
    a_tri_map = meta_idx["awayTricode"].to_dict()
    season_map = meta_idx["season"].to_dict()
    po_map = meta_idx["isPlayoff"].to_dict()
    h_won_map = meta_idx["homeWon"].to_dict()

    gids = pbp["gameId"].to_numpy()
    periods = pbp["period"].to_numpy()
    clocks = pbp["clockSeconds"].to_numpy()
    acts = pbp["actionType"].fillna("").astype(str).to_numpy()
    subs = pbp["subType"].fillna("").astype(str).to_numpy()
    tids = pbp["teamId"].to_numpy()
    pids = pbp["personId"].to_numpy()
    assists = pbp["assistPersonId"].to_numpy()
    fouls_drawn = pbp["foulDrawnPersonId"].to_numpy()
    sh_arr = pbp["scoreHome"].to_numpy()
    sa_arr = pbp["scoreAway"].to_numpy()
    poss_arr = pbp["possession"].to_numpy()
    res_arr = pbp["shotResult"].fillna("").astype(str).to_numpy()
    sdist_arr = pd.to_numeric(pbp["shotDistance"], errors="coerce").fillna(-1.0).to_numpy()

    stint_rows = []
    player_stint_rows = []
    shot_fatigue_rows = []

    n = len(pbp)
    g_start = 0
    valid_periods = 0
    total_team_periods = 0

    while g_start < n:
        gid = gids[g_start]
        g_end = g_start
        while g_end < n and gids[g_end] == gid:
            g_end += 1

        h_id = int(h_map.get(gid, 0) or 0)
        a_id = int(a_map.get(gid, 0) or 0)
        if h_id == 0 or a_id == 0:
            g_start = g_end
            continue

        h_tri = h_tri_map.get(gid, "")
        a_tri = a_tri_map.get(gid, "")
        season = season_map.get(gid, "")
        season_yr = season.split("_")[0]
        is_po = bool(po_map.get(gid, False))
        h_won = int(h_won_map.get(gid, 0))

        starters_map = _infer_period_starters(
            periods, tids, pids, assists, fouls_drawn, acts, subs, poss_arr, g_start, g_end, h_id, a_id
        )

        # Per-game player fatigue state across periods
        # Track: cum_sec, cont_sec (resets on bench sub or halftime, 50% decay across Q1->Q2 / Q3->Q4 / Q4->OT breaks),
        #        recent_bench_sec (accumulates on bench, resets when entering court), total_bench_sec, stint_count
        p_cum_sec: dict[int, float] = {}
        p_cont_sec: dict[int, float] = {}
        p_recent_bench: dict[int, float] = {}
        p_total_bench: dict[int, float] = {}
        p_stint_cnt: dict[int, int] = {}
        p_team: dict[int, int] = {}

        prev_period = 0
        stint_idx = 0

        k = g_start
        while k < g_end:
            per = int(periods[k])
            per_end = k
            while per_end < g_end and int(periods[per_end]) == per:
                per_end += 1

            per_len = 720.0 if per <= 4 else 300.0
            st_h, st_a = starters_map.get(per, (set(), set()))
            total_team_periods += 2
            lineup_valid = (len(st_h) == 5) and (len(st_a) == 5)
            if len(st_h) == 5:
                valid_periods += 1
            if len(st_a) == 5:
                valid_periods += 1

            # Apply inter-period break recovery to all players tracked so far
            if prev_period != 0 and per != prev_period:
                if prev_period == 2 and per == 3:
                    # Halftime (~15 real minutes): reset continuous fatigue & add 15 min equivalent rest
                    for pid in list(p_cont_sec.keys()):
                        p_cont_sec[pid] = 0.0
                        p_recent_bench[pid] = p_recent_bench.get(pid, 0.0) + 450.0
                else:
                    # Quarter / OT break (~2.5 real min): ~35% continuous fatigue relief + 90s rest credit
                    for pid in list(p_cont_sec.keys()):
                        p_cont_sec[pid] = p_cont_sec[pid] * 0.65
                        p_recent_bench[pid] = p_recent_bench.get(pid, 0.0) + 90.0
            prev_period = per

            on_h = set(st_h)
            on_a = set(st_a)
            for pid in on_h:
                p_team[pid] = h_id
            for pid in on_a:
                p_team[pid] = a_id

            # Track player stint stats within current stint
            stint_start_clk = per_len
            stint_sh_start = int(sh_arr[k]) if k > g_start else 0
            stint_sa_start = int(sa_arr[k]) if k > g_start else 0
            if k > g_start:
                stint_sh_start = int(sh_arr[k - 1])
                stint_sa_start = int(sa_arr[k - 1])

            # Initialize stint accumulators
            def _new_stint_stats():
                return {
                    "poss_cnt": 0,
                    "last_poss": 0,
                    "h_fga": 0,
                    "h_fgm": 0,
                    "h_3pa": 0,
                    "h_3pm": 0,
                    "h_tov": 0,
                    "a_fga": 0,
                    "a_fgm": 0,
                    "a_3pa": 0,
                    "a_3pm": 0,
                    "a_tov": 0,
                    "p_stats": {},
                }

            ss = _new_stint_stats()
            # Snapshot player fatigue at stint start
            p_cont_start = {pid: p_cont_sec.get(pid, 0.0) for pid in (on_h | on_a)}
            p_cum_start = {pid: p_cum_sec.get(pid, 0.0) for pid in (on_h | on_a)}
            p_bench_start = {pid: p_recent_bench.get(pid, 0.0) for pid in (on_h | on_a)}

            def _ensure_ps(pid: int):
                if pid not in ss["p_stats"]:
                    ss["p_stats"][pid] = {
                        "fgm": 0, "fga": 0, "fg3m": 0, "fg3a": 0,
                        "ftm": 0, "fta": 0, "tov": 0, "pf": 0, "pts": 0,
                    }
                return ss["p_stats"][pid]

            def _close_stint(end_clk: float, sh_end: int, sa_end: int, is_valid_now: bool):
                nonlocal stint_idx
                dur = max(0.0, float(stint_start_clk - end_clk))
                if dur <= 0.0 and ss["poss_cnt"] == 0:
                    return

                # Update continuous/cumulative/bench clocks for ALL tracked players
                all_known = set(p_team.keys()) | on_h | on_a
                on_court_now = on_h | on_a
                for pid in all_known:
                    if pid in on_court_now:
                        p_cum_sec[pid] = p_cum_sec.get(pid, 0.0) + dur
                        p_cont_sec[pid] = p_cont_sec.get(pid, 0.0) + dur
                        p_recent_bench[pid] = 0.0
                    else:
                        p_recent_bench[pid] = p_recent_bench.get(pid, 0.0) + dur
                        p_total_bench[pid] = p_total_bench.get(pid, 0.0) + dur

                if not is_valid_now or dur < 5.0:
                    return

                h_pts = max(0, int(sh_end - stint_sh_start))
                a_pts = max(0, int(sa_end - stint_sa_start))
                poss_est = max(ss["poss_cnt"], 1) if dur >= 15.0 else ss["poss_cnt"]

                h_list = sorted(on_h)
                a_list = sorted(on_a)
                stint_idx += 1

                h_cont_vals = [p_cont_start.get(pid, 0.0) for pid in h_list]
                a_cont_vals = [p_cont_start.get(pid, 0.0) for pid in a_list]
                h_cum_vals = [p_cum_start.get(pid, 0.0) for pid in h_list]
                a_cum_vals = [p_cum_start.get(pid, 0.0) for pid in a_list]

                stint_rows.append(
                    {
                        "gameId": gid,
                        "season": season,
                        "seasonYear": season_yr,
                        "isPlayoff": is_po,
                        "period": per,
                        "stintIdx": stint_idx,
                        "startClock": round(stint_start_clk, 2),
                        "endClock": round(end_clk, 2),
                        "durationSec": round(dur, 2),
                        "possessions": int(poss_est),
                        "homeTeamId": h_id,
                        "awayTeamId": a_id,
                        "homeTricode": h_tri,
                        "awayTricode": a_tri,
                        "homeLineup": "|".join(map(str, h_list)),
                        "awayLineup": "|".join(map(str, a_list)),
                        "homeScoreStart": int(stint_sh_start),
                        "awayScoreStart": int(stint_sa_start),
                        "homePts": h_pts,
                        "awayPts": a_pts,
                        "homeNetPts": h_pts - a_pts,
                        "homeFGA": ss["h_fga"],
                        "homeFGM": ss["h_fgm"],
                        "home3PA": ss["h_3pa"],
                        "home3PM": ss["h_3pm"],
                        "homeTOV": ss["h_tov"],
                        "awayFGA": ss["a_fga"],
                        "awayFGM": ss["a_fgm"],
                        "away3PA": ss["a_3pa"],
                        "away3PM": ss["a_3pm"],
                        "awayTOV": ss["a_tov"],
                        "homeAvgContSecStart": round(float(np.mean(h_cont_vals)), 1),
                        "awayAvgContSecStart": round(float(np.mean(a_cont_vals)), 1),
                        "homeMaxContSecStart": round(float(np.max(h_cont_vals)), 1),
                        "awayMaxContSecStart": round(float(np.max(a_cont_vals)), 1),
                        "homeAvgCumSecStart": round(float(np.mean(h_cum_vals)), 1),
                        "awayAvgCumSecStart": round(float(np.mean(a_cum_vals)), 1),
                        "homeWon": h_won,
                    }
                )

                for pid in h_list + a_list:
                    is_h = pid in on_h
                    p_stint_cnt[pid] = p_stint_cnt.get(pid, 0) + 1
                    ps = ss["p_stats"].get(pid, {"fgm": 0, "fga": 0, "fg3m": 0, "fg3a": 0, "ftm": 0, "fta": 0, "tov": 0, "pf": 0, "pts": 0})
                    player_stint_rows.append(
                        {
                            "gameId": gid,
                            "season": season,
                            "seasonYear": season_yr,
                            "isPlayoff": is_po,
                            "period": per,
                            "stintIdx": stint_idx,
                            "playerId": int(pid),
                            "teamId": h_id if is_h else a_id,
                            "oppTeamId": a_id if is_h else h_id,
                            "isHome": int(is_h),
                            "startClock": round(stint_start_clk, 2),
                            "endClock": round(end_clk, 2),
                            "durationSec": round(dur, 2),
                            "possessions": int(poss_est),
                            "stintNumber": p_stint_cnt[pid],
                            "contSecStart": round(p_cont_start.get(pid, 0.0), 1),
                            "contSecMid": round(p_cont_start.get(pid, 0.0) + dur * 0.5, 1),
                            "cumSecStart": round(p_cum_start.get(pid, 0.0), 1),
                            "cumSecMid": round(p_cum_start.get(pid, 0.0) + dur * 0.5, 1),
                            "recentBenchSec": round(p_bench_start.get(pid, 0.0), 1),
                            "teamMarginStart": int(stint_sh_start - stint_sa_start) if is_h else int(stint_sa_start - stint_sh_start),
                            "teamPts": h_pts if is_h else a_pts,
                            "oppPts": a_pts if is_h else h_pts,
                            "plusMinus": (h_pts - a_pts) if is_h else (a_pts - h_pts),
                            **ps,
                        }
                    )

            idx = k
            while idx < per_end:
                act = acts[idx]
                sub = subs[idx]
                clk = float(clocks[idx])
                sh = int(sh_arr[idx])
                sa = int(sa_arr[idx])

                if act == "substitution":
                    # Process ALL simultaneous substitutions at this exact clock tick as one boundary
                    sub_clk = clk
                    prev_sh = int(sh_arr[idx - 1]) if idx > k else stint_sh_start
                    prev_sa = int(sa_arr[idx - 1]) if idx > k else stint_sa_start
                    _close_stint(sub_clk, prev_sh, prev_sa, (len(on_h) == 5 and len(on_a) == 5))

                    while idx < per_end and acts[idx] == "substitution" and abs(float(clocks[idx]) - sub_clk) < 1e-6:
                        s_tid = int(tids[idx])
                        s_pid = int(pids[idx])
                        s_sub = subs[idx]
                        if s_pid != 0 and s_tid in (h_id, a_id):
                            p_team[s_pid] = s_tid
                            target_set = on_h if s_tid == h_id else on_a
                            if s_sub == "out":
                                target_set.discard(s_pid)
                            elif s_sub == "in":
                                target_set.add(s_pid)
                                p_cont_sec[s_pid] = 0.0  # fresh court continuous run on sub-in
                        idx += 1

                    # Reset next stint snapshot
                    stint_start_clk = sub_clk
                    stint_sh_start = int(sh_arr[idx - 1])
                    stint_sa_start = int(sa_arr[idx - 1])
                    ss = _new_stint_stats()
                    p_cont_start = {pid: p_cont_sec.get(pid, 0.0) for pid in (on_h | on_a)}
                    p_cum_start = {pid: p_cum_sec.get(pid, 0.0) for pid in (on_h | on_a)}
                    p_bench_start = {pid: p_recent_bench.get(pid, 0.0) for pid in (on_h | on_a)}
                    continue

                # Non-substitution event inside active stint
                poss_tid = int(poss_arr[idx])
                if poss_tid != 0 and poss_tid != ss["last_poss"]:
                    ss["poss_cnt"] += 1
                    ss["last_poss"] = poss_tid

                ev_tid = int(tids[idx])
                ev_pid = int(pids[idx])
                elapsed_in_stint = max(0.0, stint_start_clk - clk)
                is_valid_now = (len(on_h) == 5) and (len(on_a) == 5)

                if act in ("2pt", "3pt") and ev_pid != 0 and ev_tid in (h_id, a_id):
                    made = 1 if res_arr[idx] == "Made" else 0
                    pts_val = (3 if act == "3pt" else 2) * made
                    ps = _ensure_ps(ev_pid)
                    ps["fga"] += 1
                    ps["fgm"] += made
                    ps["pts"] += pts_val
                    if act == "3pt":
                        ps["fg3a"] += 1
                        ps["fg3m"] += made
                    if ev_tid == h_id:
                        ss["h_fga"] += 1
                        ss["h_fgm"] += made
                        if act == "3pt":
                            ss["h_3pa"] += 1
                            ss["h_3pm"] += made
                    else:
                        ss["a_fga"] += 1
                        ss["a_fgm"] += made
                        if act == "3pt":
                            ss["a_3pa"] += 1
                            ss["a_3pm"] += made

                    if is_valid_now and ev_pid in (on_h | on_a):
                        shot_fatigue_rows.append(
                            {
                                "gameId": gid,
                                "seasonYear": season_yr,
                                "isPlayoff": is_po,
                                "period": per,
                                "clockSeconds": round(clk, 2),
                                "playerId": ev_pid,
                                "teamId": ev_tid,
                                "is3PT": 1 if act == "3pt" else 0,
                                "shotDistance": float(sdist_arr[idx]),
                                "made": made,
                                "points": pts_val,
                                "isTurnover": 0,
                                "contSecAtEvent": round(p_cont_start.get(ev_pid, 0.0) + elapsed_in_stint, 1),
                                "cumSecAtEvent": round(p_cum_start.get(ev_pid, 0.0) + elapsed_in_stint, 1),
                                "recentBenchSec": round(p_bench_start.get(ev_pid, 0.0), 1),
                                "stintNumber": p_stint_cnt.get(ev_pid, 0) + 1,
                                "teamMargin": (sh - sa) if ev_tid == h_id else (sa - sh),
                            }
                        )
                elif act == "freethrow" and ev_pid != 0:
                    made = 1 if res_arr[idx] == "Made" else 0
                    ps = _ensure_ps(ev_pid)
                    ps["fta"] += 1
                    ps["ftm"] += made
                    ps["pts"] += made
                elif act == "turnover" and ev_pid != 0 and ev_tid in (h_id, a_id):
                    ps = _ensure_ps(ev_pid)
                    ps["tov"] += 1
                    if ev_tid == h_id:
                        ss["h_tov"] += 1
                    else:
                        ss["a_tov"] += 1
                    if is_valid_now and ev_pid in (on_h | on_a):
                        shot_fatigue_rows.append(
                            {
                                "gameId": gid,
                                "seasonYear": season_yr,
                                "isPlayoff": is_po,
                                "period": per,
                                "clockSeconds": round(clk, 2),
                                "playerId": ev_pid,
                                "teamId": ev_tid,
                                "is3PT": 0,
                                "shotDistance": -1.0,
                                "made": 0,
                                "points": 0,
                                "isTurnover": 1,
                                "contSecAtEvent": round(p_cont_start.get(ev_pid, 0.0) + elapsed_in_stint, 1),
                                "cumSecAtEvent": round(p_cum_start.get(ev_pid, 0.0) + elapsed_in_stint, 1),
                                "recentBenchSec": round(p_bench_start.get(ev_pid, 0.0), 1),
                                "stintNumber": p_stint_cnt.get(ev_pid, 0) + 1,
                                "teamMargin": (sh - sa) if ev_tid == h_id else (sa - sh),
                            }
                        )
                elif act == "foul" and sub == "personal" and ev_pid != 0:
                    ps = _ensure_ps(ev_pid)
                    ps["pf"] += 1

                idx += 1

            # Close final stint of period at 0.0
            _close_stint(0.0, int(sh_arr[per_end - 1]), int(sa_arr[per_end - 1]), (len(on_h) == 5 and len(on_a) == 5))
            k = per_end

        g_start = g_end

    stints_df = pd.DataFrame(stint_rows)
    pstints_df = pd.DataFrame(player_stint_rows)
    events_df = pd.DataFrame(shot_fatigue_rows)

    stints_df.to_parquet(PROCESSED_DIR / "stints.parquet", index=False)
    pstints_df.to_parquet(PROCESSED_DIR / "player_stints.parquet", index=False)
    events_df.to_parquet(PROCESSED_DIR / "player_fatigue_events.parquet", index=False)

    print(f"5-starter exact periods: {valid_periods}/{total_team_periods} ({valid_periods/max(1,total_team_periods):.1%})")
    print(f"Saved stints: {len(stints_df)} | player_stints: {len(pstints_df)} | fatigue_events: {len(events_df)}")
    return stints_df, pstints_df, events_df


if __name__ == "__main__":
    build_stints_and_fatigue()
