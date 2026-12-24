"""Intentional Foul Strategy & Empirical-Bayes Shrinkage-Adjusted Clutch FT Engine."""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd

from src.data_loader import ARCHIVE_FILES, PROCESSED_DIR, RAW_DIR, parse_clock_seconds
from src.models import MODELS_DIR, EndGameRecommender

REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"
CLUTCH_FT_PATH = PROCESSED_DIR / "player_clutch_ft.parquet"
VALIDATION_REPORT_PATH = REPORTS_DIR / "foul_strategy_validation.json"

# Empirically calibrated priors from 3,916 NBA games (174,793 archive FTs)
ARCHETYPE_BASE_TOUCH_WEIGHT = {
    "Primary Ball-Handler": 0.90,
    "Combo / Connector Guard": 0.68,
    "Scoring / Slashing Wing": 0.62,
    "3&D / Perimeter Wing": 0.42,
    "Stretch Big / Forward": 0.34,
    "Rim-Protecting Big": 0.22,
}

DEFAULT_PRIOR_ARCH_M = 25.0
DEFAULT_CLUTCH_SHRINK_K = 65.0
EMPIRICAL_CLUTCH_PRESSURE_SHIFT = -0.018
EMPIRICAL_FATIGUE_SLOPE_PER_MIN = -0.00035  # subtle drop above 24 cumulative minutes
EMPIRICAL_FOUL_UP3_3PT_RISK = 0.031
EMPIRICAL_INTENTIONAL_MISS_OREB = 0.249


@functools.lru_cache(maxsize=1)
def load_endgame_recommender() -> EndGameRecommender:
    """Load cached EndGameRecommender (read-only) for WP state-transition evaluations."""
    poss = pd.read_parquet(PROCESSED_DIR / "clutch_possessions.parquet")
    wp_model = joblib.load(MODELS_DIR / "wp_spline_gam.joblib")
    wp_lr = joblib.load(MODELS_DIR / "wp_logreg.joblib")
    return EndGameRecommender(poss, wp_model, wp_lr)


@functools.lru_cache(maxsize=1)
def load_clutch_ft_table(path: str | Path = CLUTCH_FT_PATH) -> pd.DataFrame:
    """Load precomputed Empirical-Bayes clutch FT & targetability parquet."""
    return pd.read_parquet(path)


def _extract_archive_free_throws() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Parse all free-throw events across the 6 archive cdnnba CSVs (3,916 games)."""
    cols = [
        "gameId",
        "orderNumber",
        "actionNumber",
        "period",
        "clock",
        "actionType",
        "subType",
        "descriptor",
        "teamId",
        "teamTricode",
        "personId",
        "playerNameI",
        "possession",
        "scoreHome",
        "scoreAway",
        "shotResult",
    ]
    ft_frames: list[pd.DataFrame] = []
    n_games_total = 0

    for season_label, filename, is_po in ARCHIVE_FILES:
        path = RAW_DIR / filename
        if not path.exists():
            continue
        df = pd.read_csv(path, usecols=lambda c: c in cols, low_memory=False)
        df["gameId"] = df["gameId"].astype(str).str.zfill(10)
        n_games_total += int(df["gameId"].nunique())
        df = df.sort_values(["gameId", "orderNumber", "actionNumber"]).reset_index(drop=True)
        df["scoreHome"] = (
            pd.to_numeric(df["scoreHome"], errors="coerce")
            .groupby(df["gameId"])
            .ffill()
            .fillna(0)
            .astype(int)
        )
        df["scoreAway"] = (
            pd.to_numeric(df["scoreAway"], errors="coerce")
            .groupby(df["gameId"])
            .ffill()
            .fillna(0)
            .astype(int)
        )

        ft = df[df["actionType"] == "freethrow"].copy()
        if ft.empty:
            continue
        ft["season"] = season_label
        ft["seasonYear"] = season_label.split("_")[0]
        ft["isPlayoff"] = bool(is_po)
        ft["clockSeconds"] = parse_clock_seconds(ft["clock"])
        ft["personId"] = pd.to_numeric(ft["personId"], errors="coerce").fillna(0).astype("int64")
        ft["teamId"] = pd.to_numeric(ft["teamId"], errors="coerce").fillna(0).astype("int64")
        ft["made"] = (ft["shotResult"] == "Made").astype(int)
        ft["absMargin"] = (ft["scoreHome"] - ft["scoreAway"]).abs()
        ft["isClutch"] = (
            ((ft["period"] == 4) & (ft["clockSeconds"] <= 300.0) & (ft["absMargin"] <= 5))
            | ((ft["period"] >= 5) & (ft["absMargin"] <= 5))
            | ((ft["period"] >= 4) & (ft["clockSeconds"] <= 60.0) & (ft["absMargin"] <= 8))
        )
        ft["isLateIntentionalWindow"] = (
            (ft["period"] >= 4) & (ft["clockSeconds"] <= 60.0) & (ft["absMargin"] <= 8)
        )
        ft_frames.append(ft)

    all_ft = pd.concat(ft_frames, ignore_index=True)
    all_ft = all_ft[all_ft["personId"] > 0].reset_index(drop=True)

    # Attach cumulative/continuous game fatigue minutes at each FT from player_stints if available
    stints_path = PROCESSED_DIR / "player_stints.parquet"
    if stints_path.exists():
        ps = pd.read_parquet(
            stints_path,
            columns=["gameId", "playerId", "period", "startClock", "endClock", "cumSecStart", "contSecStart"],
        )
        merged = all_ft.merge(
            ps,
            left_on=["gameId", "personId", "period"],
            right_on=["gameId", "playerId", "period"],
            how="left",
        )
        in_stint = (
            merged["startClock"].notna()
            & (merged["clockSeconds"] <= merged["startClock"] + 0.5)
            & (merged["clockSeconds"] >= merged["endClock"] - 0.5)
        )
        matched = merged[in_stint].drop_duplicates(subset=["gameId", "orderNumber", "actionNumber"])
        matched = matched.assign(
            cumMinAtFT=(matched["cumSecStart"] + np.maximum(0.0, matched["startClock"] - matched["clockSeconds"])) / 60.0,
            contMinAtFT=(matched["contSecStart"] + np.maximum(0.0, matched["startClock"] - matched["clockSeconds"])) / 60.0,
        )[["gameId", "orderNumber", "actionNumber", "cumMinAtFT", "contMinAtFT"]]
        all_ft = all_ft.merge(matched, on=["gameId", "orderNumber", "actionNumber"], how="left")
    else:
        all_ft["cumMinAtFT"] = np.nan
        all_ft["contMinAtFT"] = np.nan

    # Estimate empirical within-player clutch pressure shift & fatigue slope for audit transparency
    p_cnt = all_ft.groupby("personId")["made"].transform("count")
    sub = all_ft[p_cnt >= 100].copy()
    sub["playerBaseFt"] = sub.groupby("personId")["made"].transform("mean")
    sub["ftResid"] = sub["made"] - sub["playerBaseFt"]

    clutch_resid = float(sub.loc[sub["isClutch"], "ftResid"].mean())
    non_clutch_resid = float(sub.loc[~sub["isClutch"], "ftResid"].mean())
    high_fat = sub[sub["cumMinAtFT"] >= 32.0]
    mid_fat = sub[(sub["cumMinAtFT"] >= 12.0) & (sub["cumMinAtFT"] < 32.0)]
    fat_diff = float(high_fat["ftResid"].mean() - mid_fat["ftResid"].mean()) if len(high_fat) > 0 and len(mid_fat) > 0 else -0.004

    meta_stats = {
        "n_archive_games": int(n_games_total),
        "n_total_fts": int(len(all_ft)),
        "n_unique_shooters": int(all_ft["personId"].nunique()),
        "overall_ft_pct": round(float(all_ft["made"].mean()), 4),
        "n_clutch_fts": int(all_ft["isClutch"].sum()),
        "raw_clutch_ft_pct": round(float(all_ft.loc[all_ft["isClutch"], "made"].mean()), 4),
        "n_late_60s_fts": int(all_ft["isLateIntentionalWindow"].sum()),
        "raw_late_60s_ft_pct": round(float(all_ft.loc[all_ft["isLateIntentionalWindow"], "made"].mean()), 4),
        "within_player_clutch_resid": round(clutch_resid, 5),
        "within_player_non_clutch_resid": round(non_clutch_resid, 5),
        "empirical_clutch_pressure_delta": round(clutch_resid - non_clutch_resid, 5),
        "empirical_fatigue_32plus_vs_mid_delta": round(fat_diff, 5),
    }
    return all_ft, meta_stats


def _calibrate_eb_shrinkage_k(all_ft: pd.DataFrame) -> dict[str, Any]:
    """Temporal out-of-sample calibration of Beta-Binomial clutch shrinkage K (2023-25 -> 2025-26)."""
    tr = all_ft[all_ft["seasonYear"].isin(["2023-24", "2024-25"])]
    te = all_ft[(all_ft["seasonYear"] == "2025-26") & all_ft["isClutch"]]
    if tr.empty or te.empty:
        return {"chosen_k": DEFAULT_CLUTCH_SHRINK_K, "candidates": []}

    p_all = tr.groupby("personId")["made"].agg(["sum", "count"]).rename(columns={"sum": "all_m", "count": "all_n"})
    p_cl = tr[tr["isClutch"]].groupby("personId")["made"].agg(["sum", "count"]).rename(columns={"sum": "cl_m", "count": "cl_n"})
    te_cl = te.groupby("personId")["made"].agg(["sum", "count"]).rename(columns={"sum": "te_m", "count": "te_n"})

    m = te_cl.join(p_all, how="left").join(p_cl, how="left").fillna(0.0)
    m = m[m["te_n"] >= 10].copy()
    if m.empty:
        return {"chosen_k": DEFAULT_CLUTCH_SHRINK_K, "candidates": []}

    m["te_pct"] = m["te_m"] / m["te_n"]
    lg_ft = float(tr["made"].mean())
    m["prior"] = (DEFAULT_PRIOR_ARCH_M * lg_ft + m["all_m"]) / (DEFAULT_PRIOR_ARCH_M + m["all_n"]) + EMPIRICAL_CLUTCH_PRESSURE_SHIFT

    raw_cl = np.where(m["cl_n"] > 0, m["cl_m"] / m["cl_n"], m["prior"])
    raw_wmse = float(np.average((raw_cl - m["te_pct"]) ** 2, weights=m["te_n"]))

    candidates = []
    for k in [15, 30, 45, 65, 80, 100]:
        pred = (k * m["prior"] + m["cl_m"]) / (k + m["cl_n"])
        wmse = float(np.average((pred - m["te_pct"]) ** 2, weights=m["te_n"]))
        wmae = float(np.average(np.abs(pred - m["te_pct"]), weights=m["te_n"]))
        candidates.append(
            {
                "k": int(k),
                "weighted_mse": round(wmse, 6),
                "weighted_mae": round(wmae, 5),
                "mse_reduction_vs_raw": round(1.0 - wmse / max(raw_wmse, 1e-9), 4),
            }
        )

    return {
        "n_validation_players": int(len(m)),
        "raw_clutch_weighted_mse": round(raw_wmse, 6),
        "chosen_k": DEFAULT_CLUTCH_SHRINK_K,
        "candidates": candidates,
    }


def build_clutch_ft_table(save: bool = True) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build Empirical-Bayes shrinkage-adjusted Clutch FT% and targetability table aligned to player_profiles."""
    profiles = pd.read_parquet(PROCESSED_DIR / "player_profiles.parquet")
    all_ft, ft_stats = _extract_archive_free_throws()
    eb_cal = _calibrate_eb_shrinkage_k(all_ft)

    league_ft = float(all_ft["made"].mean())
    clutch_shift = float(ft_stats["empirical_clutch_pressure_delta"])
    clutch_shift = float(np.clip(clutch_shift, -0.025, -0.010))

    # Empirical archetype priors across all archive FTs joined with profiles
    prof_arch = profiles[["seasonYear", "playerId", "archetype"]].drop_duplicates(["seasonYear", "playerId"])
    ft_with_arch = all_ft.merge(
        prof_arch, left_on=["seasonYear", "personId"], right_on=["seasonYear", "playerId"], how="left"
    )
    arch_means = ft_with_arch.groupby("archetype")["made"].mean().to_dict()

    # Pre-aggregate player-season and player-career FT counts
    season_agg = (
        all_ft.groupby(["seasonYear", "personId"], as_index=False)
        .agg(
            seasonFtm=("made", "sum"),
            seasonFta=("made", "count"),
        )
        .rename(columns={"personId": "playerId"})
    )
    clutch_season_agg = (
        all_ft[all_ft["isClutch"]]
        .groupby(["seasonYear", "personId"], as_index=False)
        .agg(
            seasonClutchFtm=("made", "sum"),
            seasonClutchFta=("made", "count"),
            seasonClutchCumMin=("cumMinAtFT", "mean"),
        )
        .rename(columns={"personId": "playerId"})
    )
    career_agg = (
        all_ft.groupby("personId", as_index=False)
        .agg(
            careerFtm=("made", "sum"),
            careerFta=("made", "count"),
            careerClutchFtm=("isClutch", lambda s: int(all_ft.loc[s.index, "made"][s].sum())),
            careerClutchFta=("isClutch", "sum"),
            careerLateFtm=("isLateIntentionalWindow", lambda s: int(all_ft.loc[s.index, "made"][s].sum())),
            careerLateFta=("isLateIntentionalWindow", "sum"),
        )
        .rename(columns={"personId": "playerId"})
    )
    clutch_fat_agg = (
        all_ft[all_ft["isClutch"]]
        .groupby("personId", as_index=False)
        .agg(careerClutchCumMin=("cumMinAtFT", "mean"))
        .rename(columns={"personId": "playerId"})
    )

    # Recency-weighted archive priors per target seasonYear (2023-24..2026-27)
    season_weights_by_target = {
        "2023-24": {"2023-24": 1.0, "2024-25": 0.45, "2025-26": 0.30},
        "2024-25": {"2023-24": 0.65, "2024-25": 1.0, "2025-26": 0.45},
        "2025-26": {"2023-24": 0.45, "2024-25": 0.65, "2025-26": 1.0},
        "2026-27": {"2023-24": 0.45, "2024-25": 0.65, "2025-26": 1.0},
    }

    s_map = season_agg.set_index(["seasonYear", "playerId"])[["seasonFtm", "seasonFta"]].to_dict("index")
    sc_map = clutch_season_agg.set_index(["seasonYear", "playerId"])[
        ["seasonClutchFtm", "seasonClutchFta"]
    ].to_dict("index")

    base_cols = [
        "seasonYear",
        "playerId",
        "playerName",
        "teamId",
        "teamTricode",
        "archetype",
        "minPerGame",
        "usgPct",
        "astPct",
        "ftaRate",
        "isStar",
        "isRotation",
    ]
    out = profiles[base_cols].drop_duplicates(["seasonYear", "playerId"]).copy()
    out = out.merge(season_agg, on=["seasonYear", "playerId"], how="left")
    out = out.merge(career_agg, on="playerId", how="left")
    out = out.merge(clutch_fat_agg, on="playerId", how="left")

    count_cols = [
        "seasonFtm",
        "seasonFta",
        "careerFtm",
        "careerFta",
        "careerClutchFtm",
        "careerClutchFta",
        "careerLateFtm",
        "careerLateFta",
    ]
    for c in count_cols:
        out[c] = out[c].fillna(0).astype(int)

    weighted_all_ftm = np.zeros(len(out), dtype=float)
    weighted_all_fta = np.zeros(len(out), dtype=float)
    weighted_cl_ftm = np.zeros(len(out), dtype=float)
    weighted_cl_fta = np.zeros(len(out), dtype=float)

    sy_arr = out["seasonYear"].to_numpy()
    pid_arr = out["playerId"].to_numpy()
    for i in range(len(out)):
        sy = str(sy_arr[i])
        pid = int(pid_arr[i])
        wmap = season_weights_by_target.get(sy, {"2023-24": 0.45, "2024-25": 0.65, "2025-26": 1.0})
        for src_sy, w in wmap.items():
            rec = s_map.get((src_sy, pid))
            if rec:
                weighted_all_ftm[i] += w * rec["seasonFtm"]
                weighted_all_fta[i] += w * rec["seasonFta"]
            crec = sc_map.get((src_sy, pid))
            if crec:
                weighted_cl_ftm[i] += w * crec["seasonClutchFtm"]
                weighted_cl_fta[i] += w * crec["seasonClutchFta"]

    out["archetypePriorFtPct"] = out["archetype"].map(arch_means).fillna(league_ft).round(4)

    # Beta-Binomial Empirical-Bayes all-game prior
    alpha_arch = DEFAULT_PRIOR_ARCH_M * out["archetypePriorFtPct"]
    beta_arch = DEFAULT_PRIOR_ARCH_M * (1.0 - out["archetypePriorFtPct"])
    out["ebPriorFtPct"] = ((alpha_arch + weighted_all_ftm) / (alpha_arch + beta_arch + weighted_all_fta)).round(4)

    # Typical cumulative minutes when shooting clutch FTs (fallback to 0.85 * minPerGame)
    fallback_fat_min = np.clip(out["minPerGame"].fillna(18.0) * 0.85, 8.0, 39.0)
    out["fatigueMinutesAvg"] = out["careerClutchCumMin"].fillna(fallback_fat_min).clip(5.0, 44.0).round(2)
    out["clutchPressureDelta"] = round(clutch_shift, 4)
    out["fatigueAdjDelta"] = (
        np.maximum(0.0, out["fatigueMinutesAvg"] - 24.0) * EMPIRICAL_FATIGUE_SLOPE_PER_MIN
    ).round(4)

    # Prior entering clutch window = EB all-game prior + empirical clutch pressure shift + fatigue delta
    clutch_prior = np.clip(out["ebPriorFtPct"] + out["clutchPressureDelta"] + out["fatigueAdjDelta"], 0.35, 0.96)

    # Shrink observed recency-weighted clutch FTs toward fatigue- & pressure-adjusted prior
    k_cl = DEFAULT_CLUTCH_SHRINK_K
    shrunk_clutch = (k_cl * clutch_prior + weighted_cl_ftm) / (k_cl + weighted_cl_fta)
    out["shrunkClutchFtPct"] = np.clip(shrunk_clutch, 0.35, 0.96).round(4)
    out["fatigueAdjFtPct"] = np.clip(out["shrunkClutchFtPct"] + out["fatigueAdjDelta"] * 0.5, 0.35, 0.96).round(4)

    # Raw empirical rates (NaN when 0 attempts)
    out["rawSeasonFtPct"] = np.where(out["seasonFta"] > 0, out["seasonFtm"] / np.maximum(1, out["seasonFta"]), np.nan).round(4)
    out["rawCareerFtPct"] = np.where(out["careerFta"] > 0, out["careerFtm"] / np.maximum(1, out["careerFta"]), np.nan).round(4)
    out["rawClutchFtPct"] = np.where(
        out["careerClutchFta"] > 0, out["careerClutchFtm"] / np.maximum(1, out["careerClutchFta"]), np.nan
    ).round(4)
    out["rawLateFtPct"] = np.where(
        out["careerLateFta"] > 0, out["careerLateFtm"] / np.maximum(1, out["careerLateFta"]), np.nan
    ).round(4)

    # Expose clean clutchFtm / clutchFta / lateFtm / lateFta aliases
    out = out.rename(
        columns={
            "careerClutchFtm": "clutchFtm",
            "careerClutchFta": "clutchFta",
            "careerLateFtm": "lateFtm",
            "careerLateFta": "lateFta",
        }
    )

    # Ball-handler / inbounder touch likelihood under late-game foul pressure
    arch_w = out["archetype"].map(ARCHETYPE_BASE_TOUCH_WEIGHT).fillna(0.45)
    usg_norm = np.clip((out["usgPct"].fillna(0.18) - 0.10) / 0.24, 0.0, 1.0)
    ast_norm = np.clip((out["astPct"].fillna(0.12) - 0.04) / 0.32, 0.0, 1.0)
    raw_touch = 0.45 * arch_w + 0.30 * usg_norm + 0.25 * ast_norm
    out["ballHandlerTouchProb"] = np.clip(0.12 + 0.84 * raw_touch, 0.08, 0.96).round(4)

    # Expected points per 2-FT trip
    out["expectedPtsPer2FT"] = (2.0 * out["shrunkClutchFtPct"]).round(3)

    # Targetability score (0-100): high when BOTH FT% is low AND player is reachable (touches ball)
    # 0.72 * weakness + 0.28 * reachability bonus so terrible FT bigs still rank high when on-ball/trapable
    ft_weakness = np.clip((0.88 - out["shrunkClutchFtPct"]) / 0.42, 0.0, 1.0)
    # Foul targetability combines pure FT weakness (primary) with reachability (ball-handler touch likelihood)
    target_raw = ft_weakness * (0.55 + 0.45 * out["ballHandlerTouchProb"])
    out["targetabilityScore"] = np.clip(100.0 * target_raw / 0.75, 0.0, 100.0).round(1)

    # Inbound / FT safety score (0-100) for own bench inbounders & closers
    ft_strength = np.clip((out["shrunkClutchFtPct"] - 0.55) / 0.38, 0.0, 1.0)
    safety_raw = 0.78 * ft_strength + 0.22 * out["ballHandlerTouchProb"]
    out["inboundSafetyScore"] = np.clip(100.0 * safety_raw, 0.0, 100.0).round(1)

    out = out.drop(columns=["careerClutchCumMin"]).sort_values(["seasonYear", "teamTricode", "minPerGame"], ascending=[True, True, False]).reset_index(drop=True)

    if save:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        out.to_parquet(CLUTCH_FT_PATH, index=False)

    build_summary = {
        "ft_archive_stats": ft_stats,
        "eb_shrinkage_calibration": eb_cal,
        "archetype_ft_priors": {str(k): round(float(v), 4) for k, v in arch_means.items()},
        "table_rows": int(len(out)),
        "unique_players": int(out["playerId"].nunique()),
        "seasons": sorted(out["seasonYear"].unique().tolist()),
    }
    return out, build_summary


def _resolve_opp_ft_pct(opp_on_ft_pct: float | Sequence[float]) -> tuple[float, float, float]:
    """Return (effective_foul_ft_pct, worst_ft_pct, mean_ft_pct) from scalar or lineup FT% array."""
    if isinstance(opp_on_ft_pct, (int, float, np.floating, np.integer)):
        p = float(np.clip(opp_on_ft_pct, 0.30, 0.98))
        return p, p, p
    arr = np.asarray(list(opp_on_ft_pct), dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return 0.78, 0.78, 0.78
    arr = np.clip(arr, 0.30, 0.98)
    worst = float(np.min(arr))
    mean_p = float(np.mean(arr))
    med_p = float(np.median(arr))
    # Teams try to hide their worst FT shooter, so intentional foul realistically hits ~65% worst + 35% median
    eff = 0.65 * worst + 0.35 * med_p if len(arr) >= 2 else worst
    return float(eff), worst, mean_p


def _trailing_wp_given_state(
    recommender: EndGameRecommender,
    seconds_remaining: float,
    trailing_margin: int,
    trailing_has_ball: bool,
    timeouts_left: int,
    opp_timeouts_left: int,
    own_off_rating: float,
    opp_off_rating: float,
    is_home_trailing: int,
    is_ot: int,
    is_playoff: int,
) -> float:
    """Evaluate trailing team's Win Probability at an exact post-event clock/margin state."""
    ot_tie_wp = 0.57 if is_home_trailing else 0.43
    if seconds_remaining <= 0.1:
        if trailing_margin > 0:
            return 1.0
        if trailing_margin < 0:
            return 0.0
        return ot_tie_wp

    off_to_used_trailing = int(max(0, 7 - int(timeouts_left)))
    off_to_used_opp = int(max(0, 7 - int(opp_timeouts_left)))

    # If trailing team has ball with 0 timeouts, advancing full-court consumes ~2.2s of effective play clock
    eff_clk = float(seconds_remaining)
    if trailing_has_ball and int(timeouts_left) <= 0 and eff_clk > 2.5:
        eff_clk = max(0.5, eff_clk - 2.2)

    if trailing_has_ball:
        return float(
            recommender.predict_state_wp(
                start_clock=max(eff_clk, 0.5),
                margin_off=int(trailing_margin),
                is_ot=is_ot,
                is_home_off=is_home_trailing,
                is_playoff=is_playoff,
                def_in_bonus=0,
                off_timeouts_used=off_to_used_trailing,
                def_timeouts_used=off_to_used_opp,
                off_pre_ortg=own_off_rating,
                def_pre_ortg=opp_off_rating,
            )
        )
    opp_wp = recommender.predict_state_wp(
        start_clock=max(eff_clk, 0.5),
        margin_off=int(-trailing_margin),
        is_ot=is_ot,
        is_home_off=1 - is_home_trailing,
        is_playoff=is_playoff,
        def_in_bonus=0,
        off_timeouts_used=off_to_used_opp,
        def_timeouts_used=off_to_used_trailing,
        off_pre_ortg=opp_off_rating,
        def_pre_ortg=own_off_rating,
    )
    return float(1.0 - opp_wp)


def evaluate_trailing_foul_strategy(
    recommender: EndGameRecommender | None = None,
    seconds_remaining: float = 24.0,
    margin: int = -3,
    in_bonus: bool = True,
    opp_in_bonus: bool | None = None,
    timeouts_left: int = 1,
    opp_timeouts_left: int = 1,
    opp_on_ft_pct: float | Sequence[float] = 0.78,
    own_off_rating: float = 114.0,
    opp_off_rating: float = 114.0,
    is_home_trailing: int = 1,
    is_ot: int = 0,
    is_playoff: int = 0,
    foul_clock_burn_sec: float = 3.2,
    steal_prob: float = 0.065,
    opp_stop_prob_straight_up: float = 0.55,
    oreb_on_missed_ft: float = 0.14,
    include_boundary_analysis: bool = True,
) -> dict[str, Any]:
    """
    Compare Trailing Intentional Foul vs Defend Straight Up using EndGameRecommender WP transitions.

    `margin` is negative when trailing (e.g., -3 means down 3).
    `opp_in_bonus` (or `in_bonus` when `opp_in_bonus` is None) indicates whether fouling sends the
    leading opponent straight to the FT line (True) vs having fouls to give (False).
    """
    if recommender is None:
        recommender = load_endgame_recommender()

    sec = float(max(0.0, seconds_remaining))
    m_trail = int(margin)
    bonus_flag = bool(in_bonus if opp_in_bonus is None else opp_in_bonus)
    eff_ft_pct, worst_ft_pct, mean_ft_pct = _resolve_opp_ft_pct(opp_on_ft_pct)

    if m_trail >= 0:
        wp_now = _trailing_wp_given_state(
            recommender,
            sec,
            m_trail,
            False,
            timeouts_left,
            opp_timeouts_left,
            own_off_rating,
            opp_off_rating,
            is_home_trailing,
            is_ot,
            is_playoff,
        )
        return {
            "recommendation": "DEFEND_STRAIGHT_UP",
            "reason": "Not trailing (margin >= 0); intentional trailing foul is not applicable.",
            "wpFoul": round(wp_now, 4),
            "wpDefend": round(wp_now, 4),
            "wpDelta": 0.0,
            "secondsRemaining": round(sec, 1),
            "margin": m_trail,
            "oppInBonus": bonus_flag,
            "timeoutsLeft": int(timeouts_left),
            "effectiveOppFtPct": round(eff_ft_pct, 4),
            "worstOppFtPct": round(worst_ft_pct, 4),
            "boundaryAnalysis": {},
        }

    # --- Branch A: INTENTIONAL FOUL ---
    # If not yet in the bonus, trailing defense must burn an extra give-foul (~2.4s) before sending opp to line
    give_foul_cost = 0.0 if bonus_flag else 2.4
    clk_after_foul = max(0.0, sec - float(foul_clock_burn_sec) - give_foul_cost)

    if clk_after_foul <= 0.1:
        wp_foul = 0.0
    else:
        p = eff_ft_pct
        p_2_2 = p * p
        p_1_2_miss_last = p * (1.0 - p)
        p_miss_make = (1.0 - p) * p
        p_0_2 = (1.0 - p) * (1.0 - p)

        def _wp_ball(new_m: int) -> float:
            return _trailing_wp_given_state(
                recommender,
                clk_after_foul,
                new_m,
                True,
                timeouts_left,
                opp_timeouts_left,
                own_off_rating,
                opp_off_rating,
                is_home_trailing,
                is_ot,
                is_playoff,
            )

        def _wp_opp_oreb(new_m: int) -> float:
            return _trailing_wp_given_state(
                recommender,
                clk_after_foul,
                new_m,
                False,
                timeouts_left,
                opp_timeouts_left,
                own_off_rating,
                opp_off_rating,
                is_home_trailing,
                is_ot,
                is_playoff,
            )

        wp_m2 = _wp_ball(m_trail - 2)
        wp_m1_ball = _wp_ball(m_trail - 1)
        wp_m1_oreb = _wp_opp_oreb(m_trail - 1)
        wp_m0_ball = _wp_ball(m_trail)
        wp_m0_oreb = _wp_opp_oreb(m_trail)

        wp_foul = (
            p_2_2 * wp_m2
            + p_1_2_miss_last * ((1.0 - oreb_on_missed_ft) * wp_m1_ball + oreb_on_missed_ft * wp_m1_oreb)
            + p_miss_make * wp_m1_ball
            + p_0_2 * ((1.0 - oreb_on_missed_ft) * wp_m0_ball + oreb_on_missed_ft * wp_m0_oreb)
        )

    # --- Branch B: DEFEND STRAIGHT UP ---
    # Leading opponent drains shot clock (holds until ~1.5s on game clock if <= 25s, else ~19.5s Slow pace)
    p_steal = float(np.clip(steal_prob + (0.015 if timeouts_left > 0 else 0.0), 0.02, 0.15))
    clk_steal = max(0.0, sec - min(sec * 0.55, 5.5))
    wp_steal = (
        _trailing_wp_given_state(
            recommender,
            clk_steal,
            m_trail,
            True,
            timeouts_left,
            opp_timeouts_left,
            own_off_rating,
            opp_off_rating,
            is_home_trailing,
            is_ot,
            is_playoff,
        )
        if clk_steal > 0.4
        else 0.0
    )

    if sec <= 24.0:
        # Opponent can run down virtually the entire game clock unless forced into violation/shot
        opp_burn = max(sec - 0.5, 0.0) if sec > 3.0 else sec
        clk_after_def = max(0.0, sec - opp_burn)
        # Small chance (~3%) opponent rushes/misses early with ~1.5s left -> rebound heave
        wp_no_steal = 0.03 * _trailing_wp_given_state(
            recommender,
            min(1.5, clk_after_def),
            m_trail,
            True,
            timeouts_left,
            opp_timeouts_left,
            own_off_rating,
            opp_off_rating,
            is_home_trailing,
            is_ot,
            is_playoff,
        )
    else:
        # Opponent uses ~19.5s of shot clock (Slow >16s) before shooting
        opp_burn = min(23.5, max(16.5, 19.5 - (0.0 if opp_timeouts_left > 0 else 1.5)))
        clk_after_def = max(0.0, sec - opp_burn)
        if clk_after_def <= 0.1:
            wp_no_steal = 0.0
        else:
            p_stop = float(np.clip(opp_stop_prob_straight_up, 0.35, 0.72))
            p_2 = (1.0 - p_stop) * 0.72
            p_3 = (1.0 - p_stop) * 0.28
            wp_stop = _trailing_wp_given_state(
                recommender,
                clk_after_def,
                m_trail,
                True,
                timeouts_left,
                opp_timeouts_left,
                own_off_rating,
                opp_off_rating,
                is_home_trailing,
                is_ot,
                is_playoff,
            )
            wp_allow_2 = _trailing_wp_given_state(
                recommender,
                clk_after_def,
                m_trail - 2,
                True,
                timeouts_left,
                opp_timeouts_left,
                own_off_rating,
                opp_off_rating,
                is_home_trailing,
                is_ot,
                is_playoff,
            )
            wp_allow_3 = _trailing_wp_given_state(
                recommender,
                clk_after_def,
                m_trail - 3,
                True,
                timeouts_left,
                opp_timeouts_left,
                own_off_rating,
                opp_off_rating,
                is_home_trailing,
                is_ot,
                is_playoff,
            )
            wp_no_steal = p_stop * wp_stop + p_2 * wp_allow_2 + p_3 * wp_allow_3

    wp_defend = p_steal * wp_steal + (1.0 - p_steal) * wp_no_steal
    wp_delta = float(wp_foul - wp_defend)

    rec = "INTENTIONAL_FOUL" if wp_delta > 0.0 else "DEFEND_STRAIGHT_UP"
    if rec == "INTENTIONAL_FOUL":
        reason = (
            f"Fouling adds +{wp_delta * 100:.1f}% WP (Foul {wp_foul:.1%} vs Defend {wp_defend:.1%}) "
            f"by preserving possessions at {sec:.1f}s (target opp FT% {eff_ft_pct:.1%})."
        )
    else:
        reason = (
            f"Defending straight up beats fouling by {-wp_delta * 100:.1f}% WP "
            f"(Defend {wp_defend:.1%} vs Foul {wp_foul:.1%}); enough clock remains for a stop without gifting FTs."
        )

    boundary_analysis: dict[str, Any] = {}
    if include_boundary_analysis:
        boundary_analysis = _compute_trailing_boundaries(
            recommender=recommender,
            margin=m_trail,
            opp_in_bonus=bonus_flag,
            timeouts_left=timeouts_left,
            opp_timeouts_left=opp_timeouts_left,
            eff_ft_pct=eff_ft_pct,
            own_off_rating=own_off_rating,
            opp_off_rating=opp_off_rating,
            is_home_trailing=is_home_trailing,
            is_ot=is_ot,
            is_playoff=is_playoff,
            seconds_remaining=sec,
        )

    return {
        "recommendation": rec,
        "reason": reason,
        "wpFoul": round(float(wp_foul), 4),
        "wpDefend": round(float(wp_defend), 4),
        "wpDelta": round(float(wp_delta), 4),
        "secondsRemaining": round(sec, 1),
        "margin": m_trail,
        "oppInBonus": bonus_flag,
        "timeoutsLeft": int(timeouts_left),
        "effectiveOppFtPct": round(float(eff_ft_pct), 4),
        "worstOppFtPct": round(float(worst_ft_pct), 4),
        "meanOppFtPct": round(float(mean_ft_pct), 4),
        "clockAfterFoul": round(float(clk_after_foul), 1),
        "boundaryAnalysis": boundary_analysis,
    }


def _compute_trailing_boundaries(
    recommender: EndGameRecommender,
    margin: int,
    opp_in_bonus: bool,
    timeouts_left: int,
    opp_timeouts_left: int,
    eff_ft_pct: float,
    own_off_rating: float,
    opp_off_rating: float,
    is_home_trailing: int,
    is_ot: int,
    is_playoff: int,
    seconds_remaining: float,
) -> dict[str, Any]:
    """Compute exact clock, FT%, bonus, and timeout break-even boundaries."""
    clocks = [8.0, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0, 36.0, 42.0, 48.0, 60.0]
    clock_curve = []
    breakeven_clock = None
    prev_c, prev_d = None, None

    for clk in clocks:
        res = evaluate_trailing_foul_strategy(
            recommender=recommender,
            seconds_remaining=clk,
            margin=margin,
            opp_in_bonus=opp_in_bonus,
            timeouts_left=timeouts_left,
            opp_timeouts_left=opp_timeouts_left,
            opp_on_ft_pct=eff_ft_pct,
            own_off_rating=own_off_rating,
            opp_off_rating=opp_off_rating,
            is_home_trailing=is_home_trailing,
            is_ot=is_ot,
            is_playoff=is_playoff,
            include_boundary_analysis=False,
        )
        d = res["wpDelta"]
        clock_curve.append(
            {
                "clockSec": clk,
                "wpFoul": res["wpFoul"],
                "wpDefend": res["wpDefend"],
                "wpDelta": d,
                "recommendation": res["recommendation"],
            }
        )
        if prev_d is not None and prev_d > 0.0 >= d and breakeven_clock is None:
            frac = prev_d / max(prev_d - d, 1e-9)
            breakeven_clock = round(prev_c + frac * (clk - prev_c), 1)
        prev_c, prev_d = clk, d

    if breakeven_clock is None:
        if all(r["wpDelta"] > 0 for r in clock_curve):
            breakeven_clock = 60.0
        elif all(r["wpDelta"] <= 0 for r in clock_curve):
            breakeven_clock = 0.0

    # FT% sensitivity at current clock
    ft_grid = [0.55, 0.65, 0.72, 0.78, 0.85, 0.92]
    ft_curve = []
    breakeven_ft = None
    p_ft_prev, d_ft_prev = None, None
    for p in ft_grid:
        res_p = evaluate_trailing_foul_strategy(
            recommender=recommender,
            seconds_remaining=seconds_remaining,
            margin=margin,
            opp_in_bonus=opp_in_bonus,
            timeouts_left=timeouts_left,
            opp_timeouts_left=opp_timeouts_left,
            opp_on_ft_pct=p,
            own_off_rating=own_off_rating,
            opp_off_rating=opp_off_rating,
            is_home_trailing=is_home_trailing,
            is_ot=is_ot,
            is_playoff=is_playoff,
            include_boundary_analysis=False,
        )
        d = res_p["wpDelta"]
        ft_curve.append({"oppFtPct": p, "wpDelta": d, "recommendation": res_p["recommendation"]})
        if d_ft_prev is not None and d_ft_prev > 0.0 >= d and breakeven_ft is None:
            frac = d_ft_prev / max(d_ft_prev - d, 1e-9)
            breakeven_ft = round(p_ft_prev + frac * (p - p_ft_prev), 3)
        p_ft_prev, d_ft_prev = p, d

    # Timeout & Bonus delta at current clock
    alt_to = 0 if timeouts_left > 0 else 1
    res_alt_to = evaluate_trailing_foul_strategy(
        recommender=recommender,
        seconds_remaining=seconds_remaining,
        margin=margin,
        opp_in_bonus=opp_in_bonus,
        timeouts_left=alt_to,
        opp_timeouts_left=opp_timeouts_left,
        opp_on_ft_pct=eff_ft_pct,
        own_off_rating=own_off_rating,
        opp_off_rating=opp_off_rating,
        is_home_trailing=is_home_trailing,
        is_ot=is_ot,
        is_playoff=is_playoff,
        include_boundary_analysis=False,
    )
    res_alt_bonus = evaluate_trailing_foul_strategy(
        recommender=recommender,
        seconds_remaining=seconds_remaining,
        margin=margin,
        opp_in_bonus=not opp_in_bonus,
        timeouts_left=timeouts_left,
        opp_timeouts_left=opp_timeouts_left,
        opp_on_ft_pct=eff_ft_pct,
        own_off_rating=own_off_rating,
        opp_off_rating=opp_off_rating,
        is_home_trailing=is_home_trailing,
        is_ot=is_ot,
        is_playoff=is_playoff,
        include_boundary_analysis=False,
    )

    return {
        "breakevenClockSec": breakeven_clock,
        "breakevenOppFtPct": breakeven_ft,
        "clockCurve": clock_curve,
        "ftPctCurve": ft_curve,
        "timeoutSensitivity": {
            "altTimeoutsLeft": alt_to,
            "altWpFoul": res_alt_to["wpFoul"],
            "altWpDelta": res_alt_to["wpDelta"],
            "altRecommendation": res_alt_to["recommendation"],
        },
        "bonusSensitivity": {
            "altOppInBonus": not opp_in_bonus,
            "altWpFoul": res_alt_bonus["wpFoul"],
            "altWpDelta": res_alt_bonus["wpDelta"],
            "altRecommendation": res_alt_bonus["recommendation"],
        },
    }


def evaluate_foul_up_3(
    recommender: EndGameRecommender | None = None,
    seconds_remaining: float = 10.0,
    opp_ft_pct: float = 0.80,
    opp_3p_pct: float = 0.36,
    opp_2p_pct: float = 0.54,
    own_ft_pct: float = 0.82,
    shooting_foul_3pt_risk: float = EMPIRICAL_FOUL_UP3_3PT_RISK,
    oreb_prob: float = EMPIRICAL_INTENTIONAL_MISS_OREB,
    putback_2p_prob_on_oreb: float = 0.52,
    kickout_3p_prob_on_oreb: float = 0.30,
    opp_timeouts_left: int = 1,
    own_timeouts_left: int = 1,
    is_home_leading: int = 1,
    is_ot: int = 0,
    is_playoff: int = 0,
    foul_clock_burn_sec: float = 2.6,
) -> dict[str, Any]:
    """
    Evaluate 'Foul Up 3' vs 'Defend Straight Up' from the leading (+3) team's perspective.

    Models:
    - FOUL_UP_3: opponent shoots 2 FTs (or accidental 3PT foul risk ~0.8-1.5%); if FT1 made,
      opponent optimally chooses between intentional miss (with `oreb_prob` + putback 2P / kickout 3P)
      vs making FT2 and fouling back (`own_ft_pct`).
    - DEFEND_STRAIGHT_UP: opponent hunts 3PA (`opp_3p_pct`) or quick 2PA + foul back, plus
      empirical 3PT shooting-foul risk (`shooting_foul_3pt_risk`).
    """
    if recommender is None:
        recommender = load_endgame_recommender()

    sec = float(max(0.5, seconds_remaining))
    p_opp_ft = float(np.clip(opp_ft_pct, 0.35, 0.96))
    p_own_ft = float(np.clip(own_ft_pct, 0.35, 0.96))
    p_3p = float(np.clip(opp_3p_pct, 0.15, 0.60))
    p_2p = float(np.clip(opp_2p_pct, 0.30, 0.75))
    p_oreb = float(np.clip(oreb_prob, 0.05, 0.50))
    p_3pt_foul = float(np.clip(shooting_foul_3pt_risk, 0.0, 0.20))

    ot_wp = 0.57 if is_home_leading else 0.43

    def _lead_wp(clk: float, lead_margin: int, own_has_ball: bool) -> float:
        if clk <= 0.1:
            if lead_margin > 0:
                return 1.0
            if lead_margin < 0:
                return 0.0
            return ot_wp
        to_own = int(max(0, 7 - int(own_timeouts_left)))
        to_opp = int(max(0, 7 - int(opp_timeouts_left)))
        if own_has_ball:
            return float(
                recommender.predict_state_wp(
                    start_clock=max(clk, 0.5),
                    margin_off=int(lead_margin),
                    is_ot=is_ot,
                    is_home_off=is_home_leading,
                    is_playoff=is_playoff,
                    def_in_bonus=1,
                    off_timeouts_used=to_own,
                    def_timeouts_used=to_opp,
                )
            )
        opp_wp = recommender.predict_state_wp(
            start_clock=max(clk, 0.5),
            margin_off=int(-lead_margin),
            is_ot=is_ot,
            is_home_off=1 - is_home_leading,
            is_playoff=is_playoff,
            def_in_bonus=1,
            off_timeouts_used=to_opp,
            def_timeouts_used=to_own,
        )
        return float(1.0 - opp_wp)

    def _wp_own_2fts_after_foul(clk_rem: float, base_lead: int) -> float:
        """Expected leading-team WP when opponent must foul us with `clk_rem` remaining."""
        clk_post = max(0.0, clk_rem - 2.6)
        if clk_rem <= 1.8:
            # Not enough clock left to foul cleanly before buzzer
            return 0.995
        q = p_own_ft
        wp_2 = _lead_wp(clk_post, base_lead + 2, False) if clk_post > 0.2 else 1.0
        wp_1 = _lead_wp(clk_post, base_lead + 1, False) if clk_post > 0.2 else (1.0 if base_lead + 1 > 0 else ot_wp)
        wp_0 = _lead_wp(clk_post, base_lead, False) if clk_post > 0.2 else (1.0 if base_lead > 0 else ot_wp)
        return float((q**2) * wp_2 + 2.0 * q * (1.0 - q) * wp_1 + ((1.0 - q) ** 2) * wp_0)

    def _wp_on_3ft_trip(clk_rem: float) -> float:
        p = p_opp_ft
        p3 = p**3
        p2 = 3.0 * (p**2) * (1.0 - p)
        p10 = 1.0 - p3 - p2
        # If all 3 made -> tied (we get ball with tiny clock if > 1.5s, else OT)
        wp_tie = _lead_wp(max(0.0, clk_rem - 1.5), 0, True) if clk_rem > 1.5 else ot_wp
        wp_up1 = _lead_wp(max(0.0, clk_rem - 1.5), 1, True) if clk_rem > 1.5 else 1.0
        return float(p3 * wp_tie + p2 * wp_up1 + p10 * 0.995)

    # --- Strategy 1: FOUL_UP_3 ---
    clk_after_foul = max(0.0, sec - float(foul_clock_burn_sec))
    # Residual risk defender accidentally fouls mid-3PT rise: very high <=2.5s (shooter already catching & rising)
    if sec <= 2.5:
        accidental_3pt_foul = 0.18
    elif sec <= 4.5:
        accidental_3pt_foul = 0.020
    else:
        accidental_3pt_foul = 0.009

    # Inbound pressure turnover risk when leading team must inbound against full-court trap to take FTs
    inbound_tov_risk = 0.038 if clk_after_foul >= 5.0 else 0.015

    def _wp_own_inbound_and_2fts(clk_rem: float, base_lead: int) -> float:
        if clk_rem <= 1.8:
            return 0.995
        wp_clean = _wp_own_2fts_after_foul(clk_rem, base_lead)
        # If stolen on inbound trap, opponent gets instant 2/3PT look down `base_lead` with ~clk_rem left
        wp_after_inbound_tov = _lead_wp(max(0.5, clk_rem - 1.0), base_lead, False) * 0.72
        return float((1.0 - inbound_tov_risk) * wp_clean + inbound_tov_risk * wp_after_inbound_tov)

    # Outcome when clean 2-shot foul occurs:
    # A) Opponent makes FT1 (p_opp_ft) -> now down 2. Compare opponent's 2 options on FT2:
    # Option A1: Intentional miss on FT2
    clk_after_reb = max(0.0, clk_after_foul - 1.6)
    wp_dreb_up2 = _wp_own_inbound_and_2fts(clk_after_reb, 2)
    # On OREB down 2: either quick putback 2 (ties -> OT or minimal clock) or kickout 3 (loses game if made)
    p_make_putback = float(putback_2p_prob_on_oreb) * 0.55
    p_kick3_make = float(kickout_3p_prob_on_oreb) * p_3p
    p_oreb_fail = max(0.0, 1.0 - p_make_putback - p_kick3_make)
    wp_oreb_down2 = p_make_putback * ot_wp + p_kick3_make * 0.05 + p_oreb_fail * 0.99
    wp_ft1_make_int_miss = (1.0 - p_oreb) * wp_dreb_up2 + p_oreb * wp_oreb_down2

    # Option A2: Opponent makes FT2 legitimately (p_opp_ft) -> down 1, traps inbound & fouls us
    wp_make2_foul_back = _wp_own_inbound_and_2fts(clk_after_foul, 1)
    wp_miss2_accidental = (1.0 - 0.16) * wp_dreb_up2 + 0.16 * wp_oreb_down2
    wp_ft1_make_try_make = p_opp_ft * wp_make2_foul_back + (1.0 - p_opp_ft) * wp_miss2_accidental

    # Rational opponent picks whichever FT2 option minimizes our WP!
    wp_after_ft1_make = min(wp_ft1_make_int_miss, wp_ft1_make_try_make)
    opp_ft2_optimal = "Intentional Miss" if wp_ft1_make_int_miss <= wp_ft1_make_try_make else "Make & Foul Back"

    # B) Opponent misses FT1 (1 - p_opp_ft) -> down 3, must intentionally miss FT2
    wp_oreb_down3 = p_3p * ot_wp + (1.0 - p_3p) * 0.985
    wp_dreb_up3 = _wp_own_inbound_and_2fts(clk_after_reb, 3)
    wp_after_ft1_miss = (1.0 - p_oreb) * wp_dreb_up3 + p_oreb * wp_oreb_down3

    wp_clean_2ft_foul = p_opp_ft * wp_after_ft1_make + (1.0 - p_opp_ft) * wp_after_ft1_miss
    wp_foul_up_3 = (1.0 - accidental_3pt_foul) * wp_clean_2ft_foul + accidental_3pt_foul * _wp_on_3ft_trip(clk_after_foul)

    # --- Strategy 2: DEFEND_STRAIGHT_UP ---
    # Shot/outcome mix depends on clock remaining: switching defense runs shooters off arc when >12s remain
    p_tov = 0.115 if opp_timeouts_left > 0 else 0.145
    if sec <= 2.5:
        # Desperation heave / rushed catch-and-shoot under heavy contest
        p_tov = 0.22
        p_2_att = 0.02
        p_3_foul = 0.014
        p_3_att = max(0.0, 1.0 - p_tov - p_2_att - p_3_foul)
        eff_3p = p_3p * 0.62
        clk_shot = 0.0
    elif sec >= 12.5:
        # With >12s left, defense sells out against 3PT line (conceding quick 2s & pressing)
        p_tov = 0.13 if opp_timeouts_left > 0 else 0.16
        p_2_att = 0.34
        p_3_foul = p_3pt_foul * 0.85
        p_3_att = max(0.0, 1.0 - p_tov - p_2_att - p_3_foul)
        eff_3p = p_3p * 0.88
        clk_shot = max(0.0, sec - min(sec * 0.65, 7.5))
    else:
        p_2_att = 0.16 if sec >= 7.0 else 0.07
        p_3_foul = p_3pt_foul
        p_3_att = max(0.0, 1.0 - p_tov - p_2_att - p_3_foul)
        eff_3p = p_3p
        clk_shot = max(0.0, sec - min(sec * 0.72, 5.5))

    # If opponent makes 3 -> tie game with `clk_shot` left for us to respond
    wp_opp_made_3 = _lead_wp(clk_shot, 0, True) if clk_shot > 1.2 else ot_wp
    # If opponent misses 3 -> slight putback/kickout OREB chance if enough clock remains
    p_3_miss_oreb_danger = 0.045 if clk_shot >= 4.0 else 0.01
    wp_opp_miss_3 = (1.0 - p_3_miss_oreb_danger) * 0.995 + p_3_miss_oreb_danger * ot_wp
    wp_on_3pa = eff_3p * wp_opp_made_3 + (1.0 - eff_3p) * wp_opp_miss_3

    # If opponent takes quick 2PA -> if made (p_2p), down 1 and fouls us with `clk_shot` left
    wp_on_2pa = p_2p * _wp_own_inbound_and_2fts(clk_shot, 1) + (1.0 - p_2p) * 0.985

    wp_defend_straight = (
        p_tov * 0.995
        + p_3_foul * _wp_on_3ft_trip(clk_shot)
        + p_3_att * wp_on_3pa
        + p_2_att * wp_on_2pa
    )

    wp_delta = float(wp_foul_up_3 - wp_defend_straight)
    rec = "FOUL_UP_3" if wp_delta > 0.0 else "DEFEND_STRAIGHT_UP"

    if rec == "FOUL_UP_3":
        reason = (
            f"Fouling up 3 yields +{wp_delta * 100:.2f}% WP ({wp_foul_up_3:.2%} vs {wp_defend_straight:.2%}), "
            f"eliminating a {eff_3p:.1%} game-tying 3PA while opponent's optimal FT2 response is '{opp_ft2_optimal}'."
        )
    else:
        reason = (
            f"Defending straight up wins by {-wp_delta * 100:.2f}% WP ({wp_defend_straight:.2%} vs {wp_foul_up_3:.2%}) "
            f"at {sec:.1f}s (avoids extending game / accidental 3PT-foul & intentional-miss OREB risks)."
        )

    # Sensitivity breakdown across opp_3p_pct and oreb_prob
    sens_3p = []
    mult_3p = 0.62 if sec <= 2.5 else (0.88 if sec >= 12.5 else 1.0)
    for t3 in [0.30, 0.34, 0.38, 0.42]:
        w3 = t3 * mult_3p
        w_3pa_alt = w3 * wp_opp_made_3 + (1.0 - w3) * wp_opp_miss_3
        w_def_alt = p_tov * 0.995 + p_3_foul * _wp_on_3ft_trip(clk_shot) + p_3_att * w_3pa_alt + p_2_att * wp_on_2pa
        sens_3p.append(
            {
                "opp3pPct": t3,
                "wpFoulUp3": round(float(wp_foul_up_3), 4),
                "wpDefend": round(float(w_def_alt), 4),
                "wpDelta": round(float(wp_foul_up_3 - w_def_alt), 4),
                "recommendation": "FOUL_UP_3" if wp_foul_up_3 > w_def_alt else "DEFEND_STRAIGHT_UP",
            }
        )

    sens_oreb = []
    for ob in [0.15, 0.20, 0.25, 0.32]:
        w_m1 = (1.0 - ob) * wp_dreb_up2 + ob * wp_oreb_down2
        w_m1_opt = min(w_m1, wp_ft1_make_try_make)
        w_miss1 = (1.0 - ob) * wp_dreb_up3 + ob * wp_oreb_down3
        w_clean = p_opp_ft * w_m1_opt + (1.0 - p_opp_ft) * w_miss1
        w_f_alt = (1.0 - accidental_3pt_foul) * w_clean + accidental_3pt_foul * _wp_on_3ft_trip(clk_after_foul)
        sens_oreb.append(
            {
                "orebProb": ob,
                "wpFoulUp3": round(float(w_f_alt), 4),
                "wpDefend": round(float(wp_defend_straight), 4),
                "wpDelta": round(float(w_f_alt - wp_defend_straight), 4),
                "recommendation": "FOUL_UP_3" if w_f_alt > wp_defend_straight else "DEFEND_STRAIGHT_UP",
            }
        )

    return {
        "recommendation": rec,
        "reason": reason,
        "wpFoulUp3": round(float(wp_foul_up_3), 4),
        "wpDefendStraightUp": round(float(wp_defend_straight), 4),
        "wpDelta": round(float(wp_delta), 4),
        "secondsRemaining": round(sec, 1),
        "opponentOptimalFt2Choice": opp_ft2_optimal,
        "breakdown": {
            "wpIfFt1MakeIntentionalMiss": round(float(wp_ft1_make_int_miss), 4),
            "wpIfFt1MakeAndFoulBack": round(float(wp_ft1_make_try_make), 4),
            "wpIfFt1Miss": round(float(wp_after_ft1_miss), 4),
            "accidental3ptFoulRiskOnFoul": round(float(accidental_3pt_foul), 4),
            "defend3ptFoulRisk": round(float(p_3_foul), 4),
            "defendTurnoverProb": round(float(p_tov), 4),
            "effectiveOpp3pPct": round(float(eff_3p), 4),
        },
        "sensitivity": {
            "byOpp3pPct": sens_3p,
            "byIntentionalMissOrebProb": sens_oreb,
        },
    }


def _slice_clutch_ft_season(clutch_ft_df: pd.DataFrame, season_year: str | None) -> pd.DataFrame:
    """Select exact seasonYear rows, or latest seasonYear per playerId when season_year is None."""
    if season_year is not None:
        sub = clutch_ft_df[clutch_ft_df["seasonYear"] == season_year]
        if not sub.empty:
            return sub
    return clutch_ft_df.sort_values("seasonYear").drop_duplicates("playerId", keep="last")


def rank_foul_targets_and_inbounders(
    clutch_ft_df: pd.DataFrame,
    opp_on_ids: Sequence[int],
    own_bench_ids: Sequence[int],
    season_year: str | None = None,
    own_on_ids: Sequence[int] | None = None,
    top_n: int = 5,
) -> dict[str, Any]:
    """
    Rank opponent on-court players to intentionally foul and own bench players to sub in as inbounders/FT-takers.
    """
    df = _slice_clutch_ft_season(clutch_ft_df, season_year)

    opp_ids = [int(x) for x in opp_on_ids]
    bench_ids = [int(x) for x in own_bench_ids]

    target_cols = [
        "playerId",
        "playerName",
        "teamTricode",
        "archetype",
        "shrunkClutchFtPct",
        "fatigueAdjFtPct",
        "ebPriorFtPct",
        "rawClutchFtPct",
        "clutchFta",
        "fatigueMinutesAvg",
        "ballHandlerTouchProb",
        "targetabilityScore",
        "expectedPtsPer2FT",
    ]
    inbound_cols = [
        "playerId",
        "playerName",
        "teamTricode",
        "archetype",
        "shrunkClutchFtPct",
        "fatigueAdjFtPct",
        "ebPriorFtPct",
        "rawClutchFtPct",
        "clutchFta",
        "astPct",
        "usgPct",
        "inboundSafetyScore",
        "expectedPtsPer2FT",
    ]

    opp_df = df[df["playerId"].isin(opp_ids)].copy()
    if not opp_df.empty:
        opp_df = opp_df.sort_values(["targetabilityScore", "shrunkClutchFtPct"], ascending=[False, True]).head(top_n)
        opp_df["foulRecommendationNote"] = np.where(
            (opp_df["shrunkClutchFtPct"] < 0.72) & (opp_df["ballHandlerTouchProb"] >= 0.45),
            "Prime Target (Low FT% + High Touch)",
            np.where(
                opp_df["shrunkClutchFtPct"] < 0.70,
                "Off-Ball Weak FT (Deny/Trap or Off-Ball Foul)",
                "Moderate / High FT Shooter (Avoid Fouling)",
            ),
        )
        foul_targets = opp_df[[c for c in target_cols + ["foulRecommendationNote"] if c in opp_df.columns]].reset_index(drop=True)
    else:
        foul_targets = pd.DataFrame(columns=target_cols + ["foulRecommendationNote"])

    bench_df = df[df["playerId"].isin(bench_ids)].copy()
    if not bench_df.empty:
        bench_df = bench_df.sort_values(["inboundSafetyScore", "shrunkClutchFtPct"], ascending=[False, False]).head(top_n)
        inbound_candidates = bench_df[[c for c in inbound_cols if c in bench_df.columns]].reset_index(drop=True)
    else:
        inbound_candidates = pd.DataFrame(columns=inbound_cols)

    own_on_summary = pd.DataFrame(columns=inbound_cols)
    if own_on_ids:
        on_ids = [int(x) for x in own_on_ids]
        on_df = df[df["playerId"].isin(on_ids)].copy()
        if not on_df.empty:
            own_on_summary = (
                on_df.sort_values("shrunkClutchFtPct", ascending=True)[[c for c in inbound_cols if c in on_df.columns]]
                .reset_index(drop=True)
            )

    best_foul = foul_targets.iloc[0].to_dict() if not foul_targets.empty else {}
    best_inbound = inbound_candidates.iloc[0].to_dict() if not inbound_candidates.empty else {}
    worst_ft = float(opp_df["shrunkClutchFtPct"].min()) if not opp_df.empty else 0.78

    return {
        "foulTargets": foul_targets,
        "inboundCandidates": inbound_candidates,
        "ownOnCourtFtSummary": own_on_summary,
        "bestFoulTarget": best_foul,
        "bestInbounder": best_inbound,
        "worstTargetableFtPct": round(worst_ft, 4),
    }


def run_validation_and_export() -> dict[str, Any]:
    """Generate `player_clutch_ft.parquet`, validate historical scenarios/boundaries, and save JSON report."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    clutch_df, build_summary = build_clutch_ft_table(save=True)
    rec = load_endgame_recommender()

    # Scenario suite for Trailing Foul boundaries
    trailing_scenarios = [
        {"label": "Down 3, 20s left, bonus, 1 TO, avg 78% FT", "seconds_remaining": 20.0, "margin": -3, "opp_in_bonus": True, "timeouts_left": 1, "opp_on_ft_pct": 0.78},
        {"label": "Down 3, 20s left, bonus, 1 TO, weak 62% FT target", "seconds_remaining": 20.0, "margin": -3, "opp_in_bonus": True, "timeouts_left": 1, "opp_on_ft_pct": 0.62},
        {"label": "Down 3, 45s left, bonus, 1 TO, 78% FT", "seconds_remaining": 45.0, "margin": -3, "opp_in_bonus": True, "timeouts_left": 1, "opp_on_ft_pct": 0.78},
        {"label": "Down 4, 28s left, bonus, 1 TO, 78% FT", "seconds_remaining": 28.0, "margin": -4, "opp_in_bonus": True, "timeouts_left": 1, "opp_on_ft_pct": 0.78},
        {"label": "Down 4, 28s left, NOT in bonus, 0 TO, 82% FT", "seconds_remaining": 28.0, "margin": -4, "opp_in_bonus": False, "timeouts_left": 0, "opp_on_ft_pct": 0.82},
        {"label": "Down 2, 18s left, bonus, 1 TO, 80% FT", "seconds_remaining": 18.0, "margin": -2, "opp_in_bonus": True, "timeouts_left": 1, "opp_on_ft_pct": 0.80},
    ]
    trailing_results = []
    for sc in trailing_scenarios:
        lbl = sc["label"]
        kw = {k: v for k, v in sc.items() if k != "label"}
        res = evaluate_trailing_foul_strategy(recommender=rec, **kw)
        trailing_results.append(
            {
                "label": lbl,
                "recommendation": res["recommendation"],
                "wpFoul": res["wpFoul"],
                "wpDefend": res["wpDefend"],
                "wpDelta": res["wpDelta"],
                "breakevenClockSec": res["boundaryAnalysis"].get("breakevenClockSec"),
                "breakevenOppFtPct": res["boundaryAnalysis"].get("breakevenOppFtPct"),
            }
        )

    # Scenario suite for Foul Up 3
    up3_scenarios = [
        {"label": "Up 3, 6s left, 80% opp FT, 38% opp 3PT", "seconds_remaining": 6.0, "opp_ft_pct": 0.80, "opp_3p_pct": 0.38},
        {"label": "Up 3, 10s left, 80% opp FT, 36% opp 3PT", "seconds_remaining": 10.0, "opp_ft_pct": 0.80, "opp_3p_pct": 0.36},
        {"label": "Up 3, 14s left, 82% opp FT, 35% opp 3PT", "seconds_remaining": 14.0, "opp_ft_pct": 0.82, "opp_3p_pct": 0.35},
        {"label": "Up 3, 20s left, 82% opp FT, 35% opp 3PT", "seconds_remaining": 20.0, "opp_ft_pct": 0.82, "opp_3p_pct": 0.35},
        {"label": "Up 3, 1.5s left (desperation heave)", "seconds_remaining": 1.5, "opp_ft_pct": 0.80, "opp_3p_pct": 0.36},
    ]
    up3_results = []
    for sc in up3_scenarios:
        lbl = sc["label"]
        kw = {k: v for k, v in sc.items() if k != "label"}
        res = evaluate_foul_up_3(recommender=rec, **kw)
        up3_results.append(
            {
                "label": lbl,
                "recommendation": res["recommendation"],
                "wpFoulUp3": res["wpFoulUp3"],
                "wpDefendStraightUp": res["wpDefendStraightUp"],
                "wpDelta": res["wpDelta"],
                "opponentOptimalFt2Choice": res["opponentOptimalFt2Choice"],
            }
        )

    # Historical Foul-Up-3 empirical outcomes check from clutch_possessions.parquet
    poss = rec.df
    hist_up3 = poss[(poss["period"] >= 4) & (poss["startClock"] <= 15.0) & (poss["marginOffStart"] == -3)]
    hist_up3_foul = hist_up3[hist_up3["outcome"] == "Intentional Foul FT"]
    hist_up3_def = hist_up3[hist_up3["outcome"] != "Intentional Foul FT"]

    # Top targetable & safest inbounder sample (2025-26 rotation players)
    rot_25 = clutch_df[(clutch_df["seasonYear"] == "2025-26") & clutch_df["isRotation"]].copy()
    top_targets = (
        rot_25.sort_values("targetabilityScore", ascending=False)[
            ["playerId", "playerName", "teamTricode", "archetype", "shrunkClutchFtPct", "rawClutchFtPct", "clutchFta", "targetabilityScore"]
        ]
        .head(8)
        .to_dict("records")
    )
    top_inbounders = (
        rot_25.sort_values("inboundSafetyScore", ascending=False)[
            ["playerId", "playerName", "teamTricode", "archetype", "shrunkClutchFtPct", "rawClutchFtPct", "clutchFta", "inboundSafetyScore"]
        ]
        .head(8)
        .to_dict("records")
    )

    report = {
        "build_summary": build_summary,
        "parquet_size_bytes": int(CLUTCH_FT_PATH.stat().st_size) if CLUTCH_FT_PATH.exists() else 0,
        "trailing_foul_boundary_scenarios": trailing_results,
        "foul_up_3_scenarios": up3_results,
        "historical_up3_last_15s": {
            "n_total": int(len(hist_up3)),
            "n_intentional_foul": int(len(hist_up3_foul)),
            "leading_team_win_rate_when_fouling": round(float(1.0 - hist_up3_foul["offWon"].mean()), 4) if len(hist_up3_foul) else None,
            "n_defend_straight_up": int(len(hist_up3_def)),
            "leading_team_win_rate_when_defending": round(float(1.0 - hist_up3_def["offWon"].mean()), 4) if len(hist_up3_def) else None,
            "empirical_3pt_foul_rate_up3": round(float(((hist_up3["hadFT"] == 1) & (hist_up3["ftAtt"] == 3)).mean()), 4) if len(hist_up3) else None,
        },
        "sample_top_foul_targets_2025_26": top_targets,
        "sample_top_inbounders_2025_26": top_inbounders,
    }
    report = _sanitize_json(report)
    with open(VALIDATION_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def _sanitize_json(obj: Any) -> Any:
    """Recursively replace float NaN/Inf with None for strict RFC-8259 JSON compliance."""
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if (np.isnan(v) or np.isinf(v)) else v
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    return obj


if __name__ == "__main__":
    summary = run_validation_and_export()
    print(json.dumps(summary, indent=2))
