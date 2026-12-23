"""Player-specific time-played fatigue curves, bench-rest bounce, and stamina outlier detection."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.fatigue_gatorade import compute_gatorade_score
from src.player_profiles import PROCESSED_DIR

REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"


def _weighted_slope(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 20 or np.std(x) < 1e-6:
        return 0.0
    xc = x - np.mean(x)
    yc = y - np.mean(y)
    denom = float(np.sum(xc * xc))
    return float(np.sum(xc * yc) / denom) if denom > 0 else 0.0


def build_player_fatigue_deep_dive() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-player fatigue curves across time-played buckets and identify true NBA outliers."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ev = pd.read_parquet(PROCESSED_DIR / "player_fatigue_events.parquet")
    ps = pd.read_parquet(PROCESSED_DIR / "player_stints.parquet")
    prof = pd.read_parquet(PROCESSED_DIR / "player_profiles.parquet")

    # Latest profile metadata per playerId (2025-26 preferred, else latest season)
    latest_prof = (
        prof.sort_values("seasonYear")
        .drop_duplicates("playerId", keep="last")[
            ["playerId", "playerName", "teamTricode", "archetype", "age", "usgPct", "heightInches", "wingspanInches", "avgSpeed", "minPerGame", "isStar"]
        ]
        .copy()
    )
    p_bio = prof[["seasonYear", "playerId", "age", "usgPct"]].drop_duplicates(["seasonYear", "playerId"])

    # Prepare non-garbage shot events
    shots = ev[(ev["isTurnover"] == 0) & (ev["teamMargin"].abs() <= 15)].merge(
        p_bio, on=["seasonYear", "playerId"], how="left"
    )
    shots["efg"] = np.where(shots["is3PT"] == 1, 1.5 * shots["made"], 1.0 * shots["made"])
    shots["isRim"] = ((shots["shotDistance"] >= 0) & (shots["shotDistance"] <= 5.0)).astype(float)
    shots["contMin"] = shots["contSecAtEvent"] / 60.0
    shots["cumMin"] = shots["cumSecAtEvent"] / 60.0
    shots["benchMin"] = shots["recentBenchSec"] / 60.0
    shots["gatorade"] = compute_gatorade_score(
        shots["contSecAtEvent"],
        shots["cumSecAtEvent"],
        shots["recentBenchSec"],
        shots["age"].fillna(26.0),
        shots["usgPct"].fillna(0.20),
    )
    shots["contBucket"] = pd.cut(
        shots["contMin"], bins=[-0.1, 3.0, 6.0, 9.0, 30.0], labels=["0-3m", "3-6m", "6-9m", "9m+"]
    )
    shots["cumBucket"] = pd.cut(
        shots["cumMin"], bins=[-0.1, 12.0, 24.0, 32.0, 60.0], labels=["0-12m", "12-24m", "24-32m", "32m+"]
    )
    shots["gatBucket"] = pd.cut(
        shots["gatorade"], bins=[0.0, 60.0, 80.0, 101.0], labels=["Fatigued (<60)", "Normal (60-79)", "Fresh (80-100)"]
    )

    # Prepare turnover events for per-player TOV% across Gatorade buckets
    all_ev = ev[ev["teamMargin"].abs() <= 15].merge(p_bio, on=["seasonYear", "playerId"], how="left")
    all_ev["gatorade"] = compute_gatorade_score(
        all_ev["contSecAtEvent"],
        all_ev["cumSecAtEvent"],
        all_ev["recentBenchSec"],
        all_ev["age"].fillna(26.0),
        all_ev["usgPct"].fillna(0.20),
    )
    all_ev["gatBucket"] = pd.cut(
        all_ev["gatorade"], bins=[0.0, 60.0, 80.0, 101.0], labels=["Fatigued (<60)", "Normal (60-79)", "Fresh (80-100)"]
    )

    # Prepare player stints for per-player NetRtg/100 across Gatorade tiers
    ps_ng = ps[(ps["possessions"] >= 2) & (ps["teamMarginStart"].abs() <= 15)].merge(
        p_bio, on=["seasonYear", "playerId"], how="left"
    )
    ps_ng["gatorade"] = compute_gatorade_score(
        ps_ng["contSecMid"],
        ps_ng["cumSecMid"],
        ps_ng["recentBenchSec"],
        ps_ng["age"].fillna(26.0),
        ps_ng["usgPct"].fillna(0.20),
    )
    ps_ng["gatBucket"] = pd.cut(
        ps_ng["gatorade"], bins=[0.0, 60.0, 80.0, 101.0], labels=["Fatigued (<60)", "Normal (60-79)", "Fresh (80-100)"]
    )

    # Build 2023-26 multi-season player curve table (high sample size per player!)
    bucket_rows = []
    summary_rows = []

    # Pre-group for speed
    ev_by_p = {pid: g for pid, g in all_ev.groupby("playerId")}
    ps_by_p = {pid: g for pid, g in ps_ng.groupby("playerId")}

    for pid, g in shots.groupby("playerId"):
        total_fga = len(g)
        if total_fga < 150:
            continue

        base_efg = float(g["efg"].mean())
        base_rim = float(g["isRim"].mean())
        base_3pa = float(g["is3PT"].mean())

        # Continuous minute buckets (for interactive player curve plots)
        for b_type, col in [("continuous_min", "contBucket"), ("cumulative_min", "cumBucket"), ("gatorade_tier", "gatBucket")]:
            for b_lbl, bg in g.groupby(col, observed=True):
                bucket_rows.append(
                    {
                        "playerId": int(pid),
                        "curveType": b_type,
                        "bucket": str(b_lbl),
                        "fga": int(len(bg)),
                        "efg": round(float(bg["efg"].mean()), 4),
                        "efgDeltaVsBase": round(float(bg["efg"].mean() - base_efg), 4),
                        "threeShare": round(float(bg["is3PT"].mean()), 4),
                        "rimShare": round(float(bg["isRim"].mean()), 4),
                    }
                )

        # Gatorade Fresh (>=80) vs Fatigued (<60) comparisons
        g_fresh = g[g["gatorade"] >= 80.0]
        g_tired = g[g["gatorade"] < 60.0]
        n_fresh = len(g_fresh)
        n_tired = len(g_tired)

        fresh_efg = float(g_fresh["efg"].mean()) if n_fresh >= 20 else np.nan
        tired_efg = float(g_tired["efg"].mean()) if n_tired >= 20 else np.nan
        efg_delta_raw = (tired_efg - fresh_efg) if (not np.isnan(fresh_efg) and not np.isnan(tired_efg)) else np.nan
        # Exact two-sample standard error and z-score for Fresh vs Fatigued eFG%
        if n_fresh >= 20 and n_tired >= 20:
            se_fresh = float(g_fresh["efg"].std(ddof=1)) / np.sqrt(n_fresh)
            se_tired = float(g_tired["efg"].std(ddof=1)) / np.sqrt(n_tired)
            efg_se = float(np.sqrt(se_fresh**2 + se_tired**2))
            efg_z = float(efg_delta_raw / max(efg_se, 1e-6))
        else:
            efg_se, efg_z = np.nan, np.nan
        # Empirical-Bayes shrunk fatigue delta (prior_w = 100 tired shots toward population avg -0.015)
        n_eff = min(n_fresh, n_tired)
        efg_delta_shrunk = (
            float((n_eff * efg_delta_raw + 100.0 * 0.0) / (n_eff + 100.0)) if not np.isnan(efg_delta_raw) else 0.0
        )

        rim_delta = (
            float(g_tired["isRim"].mean() - g_fresh["isRim"].mean())
            if (n_fresh >= 20 and n_tired >= 20)
            else np.nan
        )
        three_delta = (
            float(g_tired["is3PT"].mean() - g_fresh["is3PT"].mean())
            if (n_fresh >= 20 and n_tired >= 20)
            else np.nan
        )

        # Peak continuous (3-6m) vs Extended continuous (9m+)
        g_peak_c = g[(g["contMin"] >= 3.0) & (g["contMin"] < 6.0)]
        g_ext_c = g[g["contMin"] >= 9.0]
        ext_cont_delta = (
            float(g_ext_c["efg"].mean() - g_peak_c["efg"].mean())
            if (len(g_peak_c) >= 30 and len(g_ext_c) >= 25)
            else np.nan
        )

        # Slopes past warm-up (contMin >= 3) & cumulative minutes
        g_post_warm = g[g["contMin"] >= 3.0]
        cont_slope_6m = _weighted_slope(g_post_warm["contMin"].to_numpy(), g_post_warm["efg"].to_numpy()) * 6.0
        cum_slope_12m = _weighted_slope(g["cumMin"].to_numpy(), g["efg"].to_numpy()) * 12.0

        # Bench bounce: cumMin >= 16 & contMin <= 4 after 6+ min rest vs <2 min rest
        g_ret = g[(g["cumMin"] >= 16.0) & (g["contMin"] <= 4.0)]
        g_rested = g_ret[g_ret["benchMin"] >= 6.0]
        g_norest = g_ret[g_ret["benchMin"] < 2.0]
        n_rest, n_norest = len(g_rested), len(g_norest)
        if n_rest >= 35 and n_norest >= 35:
            bench_bounce = float(g_rested["efg"].mean() - g_norest["efg"].mean())
            n_bb_eff = min(n_rest, n_norest)
            shrunk_bench_bounce = float((n_bb_eff * bench_bounce) / (n_bb_eff + 80.0))
        else:
            bench_bounce = np.nan
            shrunk_bench_bounce = np.nan

        # Turnover rate Fresh vs Fatigued
        ev_p = ev_by_p.get(pid)
        tov_fresh = float(ev_p[ev_p["gatorade"] >= 80.0]["isTurnover"].mean()) if ev_p is not None and (ev_p["gatorade"] >= 80.0).sum() >= 30 else np.nan
        tov_tired = float(ev_p[ev_p["gatorade"] < 60.0]["isTurnover"].mean()) if ev_p is not None and (ev_p["gatorade"] < 60.0).sum() >= 30 else np.nan
        tov_delta = (tov_tired - tov_fresh) if (not np.isnan(tov_fresh) and not np.isnan(tov_tired)) else np.nan

        # Stint NetRtg/100 Fresh vs Fatigued
        ps_p = ps_by_p.get(pid)
        net_fresh = net_tired = net_delta = np.nan
        if ps_p is not None:
            pf = ps_p[ps_p["gatorade"] >= 80.0]
            pt = ps_p[ps_p["gatorade"] < 60.0]
            if pf["possessions"].sum() >= 150 and pt["possessions"].sum() >= 150:
                net_fresh = float(pf["plusMinus"].sum() * 100.0 / pf["possessions"].sum())
                net_tired = float(pt["plusMinus"].sum() * 100.0 / pt["possessions"].sum())
                net_delta = net_tired - net_fresh

        # Recommended continuous stint cap based on player-specific fade
        if not np.isnan(efg_delta_raw) and efg_delta_raw <= -0.04:
            rec_cap = 7.0
        elif not np.isnan(ext_cont_delta) and ext_cont_delta <= -0.035:
            rec_cap = 8.0
        elif not np.isnan(efg_delta_raw) and efg_delta_raw >= 0.01:
            rec_cap = 11.0
        else:
            rec_cap = 9.0

        summary_rows.append(
            {
                "playerId": int(pid),
                "totalFGA": int(total_fga),
                "freshFGA": int(n_fresh),
                "tiredFGA": int(n_tired),
                "baseEFG": round(base_efg, 4),
                "baseRimShare": round(base_rim, 4),
                "base3PAShare": round(base_3pa, 4),
                "freshEFG": round(fresh_efg, 4) if not np.isnan(fresh_efg) else np.nan,
                "tiredEFG": round(tired_efg, 4) if not np.isnan(tired_efg) else np.nan,
                "tiredVsFreshEFG": round(efg_delta_raw, 4) if not np.isnan(efg_delta_raw) else np.nan,
                "tiredVsFreshSE": round(efg_se, 4) if not np.isnan(efg_se) else np.nan,
                "tiredVsFreshZ": round(efg_z, 2) if not np.isnan(efg_z) else np.nan,
                "shrunkTiredVsFreshEFG": round(efg_delta_shrunk, 4),
                "extContVsPeakEFG": round(ext_cont_delta, 4) if not np.isnan(ext_cont_delta) else np.nan,
                "contSlopePer6m": round(cont_slope_6m, 4),
                "cumSlopePer12m": round(cum_slope_12m, 4),
                "tiredRimDelta": round(rim_delta, 4) if not np.isnan(rim_delta) else np.nan,
                "tired3PADelta": round(three_delta, 4) if not np.isnan(three_delta) else np.nan,
                "tiredTOVDelta": round(tov_delta, 4) if not np.isnan(tov_delta) else np.nan,
                "benchBounceEFG": round(bench_bounce, 4) if not np.isnan(bench_bounce) else np.nan,
                "shrunkBenchBounceEFG": round(shrunk_bench_bounce, 4) if not np.isnan(shrunk_bench_bounce) else np.nan,
                "benchBounceN": int(min(n_rest, n_norest)),
                "freshNet100": round(net_fresh, 2) if not np.isnan(net_fresh) else np.nan,
                "tiredNet100": round(net_tired, 2) if not np.isnan(net_tired) else np.nan,
                "tiredVsFreshNet100": round(net_delta, 2) if not np.isnan(net_delta) else np.nan,
                "recMaxContMin": rec_cap,
            }
        )

    sum_df = pd.DataFrame(summary_rows).merge(latest_prof, on="playerId", how="inner")
    curves_df = pd.DataFrame(bucket_rows).merge(
        latest_prof[["playerId", "playerName", "teamTricode", "archetype"]], on="playerId", how="inner"
    )

    # Classify true outliers among qualified high-sample players (>= 450 FGA, >= 80 tired FGA, >= 80 fresh FGA)
    qual = (sum_df["totalFGA"] >= 450) & (sum_df["tiredFGA"] >= 80) & (sum_df["freshFGA"] >= 80)
    sum_df["qualifiedOutlierPool"] = qual

    def _outlier_label(r) -> str:
        if not r["qualifiedOutlierPool"]:
            return "Low Sample (<80 tired FGA)"
        d = r["shrunkTiredVsFreshEFG"]
        z = r["tiredVsFreshZ"]
        if pd.isna(d) or pd.isna(z):
            return "Standard Curve"
        if d >= 0.015 and z >= 1.5:
            return "Ironman Outlier (Thrives Late)"
        if d <= -0.030 and z <= -1.5:
            return "Heavy-Fade Outlier (Sub Early)"
        if pd.notna(r["tired3PADelta"]) and r["tired3PADelta"] >= 0.06 and pd.notna(r["tiredRimDelta"]) and r["tiredRimDelta"] <= -0.04:
            return "Jumper-Drift Outlier (Stops Driving)"
        if pd.notna(r["shrunkBenchBounceEFG"]) and r["shrunkBenchBounceEFG"] >= 0.035:
            return "Bench-Bounce Outlier (Needs 6m+ Rest)"
        return "Standard Fatigue Curve"

    sum_df["fatigueOutlierType"] = sum_df.apply(_outlier_label, axis=1)
    sum_df = sum_df.sort_values("totalFGA", ascending=False).reset_index(drop=True)

    sum_df.to_parquet(PROCESSED_DIR / "player_fatigue_summary.parquet", index=False)
    curves_df.to_parquet(PROCESSED_DIR / "player_fatigue_curves.parquet", index=False)

    q_df = sum_df[sum_df["qualifiedOutlierPool"]].copy()
    ironmen = q_df.sort_values("shrunkTiredVsFreshEFG", ascending=False).head(12)
    faders = q_df.sort_values("shrunkTiredVsFreshEFG", ascending=True).head(12)
    bouncers = q_df.dropna(subset=["shrunkBenchBounceEFG"]).sort_values("shrunkBenchBounceEFG", ascending=False).head(10)
    jump_drift = q_df.dropna(subset=["tired3PADelta"]).sort_values("tired3PADelta", ascending=False).head(10)

    report = {
        "total_players_profiled": int(len(sum_df)),
        "qualified_outlier_pool": int(len(q_df)),
        "outlier_counts": sum_df["fatigueOutlierType"].value_counts().to_dict(),
        "ironman_outliers": ironmen[["playerName", "teamTricode", "age", "totalFGA", "freshFGA", "tiredFGA", "freshEFG", "tiredEFG", "tiredVsFreshEFG", "shrunkTiredVsFreshEFG", "tiredVsFreshZ", "tiredVsFreshNet100", "recMaxContMin"]].to_dict("records"),
        "heavy_fade_outliers": faders[["playerName", "teamTricode", "age", "totalFGA", "freshFGA", "tiredFGA", "freshEFG", "tiredEFG", "tiredVsFreshEFG", "shrunkTiredVsFreshEFG", "tiredVsFreshZ", "tiredRimDelta", "tired3PADelta", "tiredVsFreshNet100", "recMaxContMin"]].to_dict("records"),
        "bench_bounce_outliers": bouncers[["playerName", "teamTricode", "totalFGA", "benchBounceN", "benchBounceEFG", "shrunkBenchBounceEFG", "baseEFG", "tiredVsFreshEFG"]].to_dict("records"),
        "jumper_drift_outliers": jump_drift[["playerName", "teamTricode", "totalFGA", "tired3PADelta", "tiredRimDelta", "tiredVsFreshEFG"]].to_dict("records"),
    }
    with open(REPORTS_DIR / "player_fatigue_outliers.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Profiled {len(sum_df)} players ({len(q_df)} qualified >=450 FGA & >=80 tired/fresh FGA)")
    print("Outlier counts:", report["outlier_counts"])
    print("\n=== TOP 10 HEAVY-FADE OUTLIERS (Shrunk & Statistically Tested) ===")
    print(faders[["playerName", "teamTricode", "age", "freshFGA", "tiredFGA", "freshEFG", "tiredEFG", "tiredVsFreshEFG", "shrunkTiredVsFreshEFG", "tiredVsFreshZ", "recMaxContMin"]].head(10).to_string(index=False))
    print("\n=== TOP 10 IRONMAN OUTLIERS (Shrunk & Statistically Tested) ===")
    print(ironmen[["playerName", "teamTricode", "age", "freshFGA", "tiredFGA", "freshEFG", "tiredEFG", "tiredVsFreshEFG", "shrunkTiredVsFreshEFG", "tiredVsFreshZ", "recMaxContMin"]].head(10).to_string(index=False))
    print("\n=== TOP 8 BENCH-BOUNCE OUTLIERS (Shrunk After 6+ Min Rest vs No Rest) ===")
    print(bouncers[["playerName", "teamTricode", "benchBounceN", "benchBounceEFG", "shrunkBenchBounceEFG", "tiredVsFreshEFG"]].head(8).to_string(index=False))
    return sum_df, curves_df


if __name__ == "__main__":
    build_player_fatigue_deep_dive()
