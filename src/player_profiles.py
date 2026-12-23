"""Fetch, merge, and cluster NBA player biometrics, combine wingspan, speed tracking, and season impact."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from nba_api.stats.endpoints import (
    draftcombinestats,
    leaguedashplayerbiostats,
    leaguedashplayerstats,
    leaguedashptstats,
)
from scipy.cluster.vq import kmeans2, whiten

RAW_PLAYERS_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "players"
PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"

SEASONS = ["2023-24", "2024-25", "2025-26", "2026-27"]

STYLE_COLS = [
    "usgPct",
    "astPct",
    "fg3aShare",
    "ftaRate",
    "orebPct",
    "drebPct",
    "blkPer36",
    "stlPer36",
]


def _fetch_combine_table() -> pd.DataFrame:
    cache = RAW_PLAYERS_DIR / "draft_combine_all.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    dc = draftcombinestats.DraftCombineStats(season_all_time="All Time", timeout=30).get_data_frames()[0]
    dc = dc.copy()
    dc["PLAYER_ID"] = pd.to_numeric(dc["PLAYER_ID"], errors="coerce").fillna(0).astype("int64")
    dc = dc[dc["PLAYER_ID"] != 0].sort_values("SEASON").drop_duplicates("PLAYER_ID", keep="last")
    dc.to_parquet(cache, index=False)
    return dc


def fetch_season_player_tables(season: str) -> pd.DataFrame:
    """Fetch BioStats, Base, Advanced, and SpeedDistance tracking for one NBA season."""
    cache = RAW_PLAYERS_DIR / f"merged_{season}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)

    bio = leaguedashplayerbiostats.LeagueDashPlayerBioStats(season=season, timeout=25).get_data_frames()[0]
    time.sleep(0.45)
    base = leaguedashplayerstats.LeagueDashPlayerStats(
        season=season, measure_type_detailed_defense="Base", per_mode_detailed="Per36", timeout=25
    ).get_data_frames()[0]
    time.sleep(0.45)
    adv = leaguedashplayerstats.LeagueDashPlayerStats(
        season=season, measure_type_detailed_defense="Advanced", timeout=25
    ).get_data_frames()[0]
    time.sleep(0.45)
    spd = leaguedashptstats.LeagueDashPtStats(
        season=season, pt_measure_type="SpeedDistance", player_or_team="Player", timeout=25
    ).get_data_frames()[0]
    time.sleep(0.45)

    # Select clean non-overlapping columns
    bio_sub = bio[
        [
            "PLAYER_ID",
            "PLAYER_NAME",
            "TEAM_ID",
            "TEAM_ABBREVIATION",
            "AGE",
            "PLAYER_HEIGHT_INCHES",
            "PLAYER_WEIGHT",
            "GP",
            "OREB_PCT",
            "DREB_PCT",
            "USG_PCT",
            "TS_PCT",
            "AST_PCT",
        ]
    ].copy()

    base_sub = base[["PLAYER_ID", "FGA", "FG3A", "FTA", "STL", "BLK", "PTS", "TOV"]].rename(
        columns={
            "FGA": "fgaPer36",
            "FG3A": "fg3aPer36",
            "FTA": "ftaPer36",
            "STL": "stlPer36",
            "BLK": "blkPer36",
            "PTS": "ptsPer36",
            "TOV": "tovPer36",
        }
    )

    adv_sub = adv[["PLAYER_ID", "MIN", "OFF_RATING", "DEF_RATING", "NET_RATING", "PACE", "PIE"]].rename(
        columns={
            "MIN": "minPerGameRaw",
            "OFF_RATING": "offRating",
            "DEF_RATING": "defRating",
            "NET_RATING": "netRating",
            "PACE": "playerPace",
            "PIE": "pie",
        }
    )

    spd_sub = spd[["PLAYER_ID", "AVG_SPEED", "AVG_SPEED_OFF", "AVG_SPEED_DEF", "DIST_MILES"]].rename(
        columns={
            "AVG_SPEED": "avgSpeed",
            "AVG_SPEED_OFF": "avgSpeedOff",
            "AVG_SPEED_DEF": "avgSpeedDef",
            "DIST_MILES": "distMilesTotal",
        }
    )

    m = bio_sub.merge(base_sub, on="PLAYER_ID", how="left").merge(adv_sub, on="PLAYER_ID", how="left").merge(spd_sub, on="PLAYER_ID", how="left")
    m["seasonYear"] = season
    m.to_parquet(cache, index=False)
    return m


def _assign_archetypes(df: pd.DataFrame) -> pd.DataFrame:
    """Cluster rotation players into interpretable basketball style archetypes via scipy kmeans2."""
    out = df.copy()
    rot_mask = (out["minTotal"] >= 150) & (out["gp"] >= 8)
    feat_cols = STYLE_COLS + ["heightInches"]

    X = out[feat_cols].astype(float).fillna(out[feat_cols].median())
    mu = X.loc[rot_mask].mean()
    sd = X.loc[rot_mask].std().replace(0, 1.0)
    Z = (X - mu) / sd

    # Deterministic 6-archetype clustering on rotation players
    rng = np.random.default_rng(42)
    Z_rot = Z.loc[rot_mask].to_numpy()
    init_idx = rng.choice(len(Z_rot), size=6, replace=False)
    centroids, _ = kmeans2(Z_rot, Z_rot[init_idx], iter=40, minit="matrix")

    # Assign all players to nearest centroid
    dists = np.linalg.norm(Z.to_numpy()[:, None, :] - centroids[None, :, :], axis=2)
    cluster_ids = np.argmin(dists, axis=1)
    out["archetypeCluster"] = cluster_ids

    # Name clusters deterministically from centroid profiles
    c_df = pd.DataFrame(centroids, columns=feat_cols)
    used_names: set[str] = set()
    cluster_names: dict[int, str] = {}

    # Order-specific greedy matching to canonical basketball roles
    candidates = [
        ("Rim-Protecting Big", c_df["blkPer36"] + c_df["orebPct"] + c_df["heightInches"] - c_df["fg3aShare"]),
        ("Stretch Big / Forward", c_df["heightInches"] + c_df["drebPct"] + 0.8 * c_df["fg3aShare"] - c_df["astPct"]),
        ("Primary Ball-Handler", c_df["astPct"] + c_df["usgPct"] - 0.8 * c_df["heightInches"]),
        ("Scoring / Slashing Wing", c_df["usgPct"] + c_df["ftaRate"] - 0.3 * c_df["astPct"]),
        ("3&D / Perimeter Wing", c_df["fg3aShare"] + c_df["stlPer36"] - 0.5 * c_df["usgPct"]),
        ("Combo / Connector Guard", -c_df["heightInches"] + 0.5 * c_df["astPct"] + 0.5 * c_df["fg3aShare"]),
    ]
    for label, score_series in candidates:
        ranked = score_series.sort_values(ascending=False).index.tolist()
        for cid in ranked:
            if cid not in cluster_names and label not in used_names:
                cluster_names[cid] = label
                used_names.add(label)
                break

    out["archetype"] = out["archetypeCluster"].map(cluster_names)
    # Save standardized style vector columns for fast same-type similarity lookup
    for col in STYLE_COLS:
        out[f"z_{col}"] = Z[col].round(4)
    return out


def build_player_profiles() -> pd.DataFrame:
    """Build and persist unified player biometric, combine, speed, impact, and archetype profiles."""
    RAW_PLAYERS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    combine = _fetch_combine_table()
    comb_cols = combine[
        [
            "PLAYER_ID",
            "HEIGHT_WO_SHOES",
            "HEIGHT_W_SHOES",
            "WINGSPAN",
            "STANDING_REACH",
            "THREE_QUARTER_SPRINT",
            "LANE_AGILITY_TIME",
            "MAX_VERTICAL_LEAP",
        ]
    ].rename(
        columns={
            "PLAYER_ID": "playerId",
            "HEIGHT_WO_SHOES": "combineHeightWoShoes",
            "HEIGHT_W_SHOES": "combineHeightWShoes",
            "WINGSPAN": "wingspanInches",
            "STANDING_REACH": "standingReachInches",
            "THREE_QUARTER_SPRINT": "sprint3QSec",
            "LANE_AGILITY_TIME": "laneAgilitySec",
            "MAX_VERTICAL_LEAP": "maxVertIn",
        }
    )

    season_frames = [fetch_season_player_tables(s) for s in SEASONS]
    all_p = pd.concat(season_frames, ignore_index=True)

    all_p = all_p.rename(
        columns={
            "PLAYER_ID": "playerId",
            "PLAYER_NAME": "playerName",
            "TEAM_ID": "teamId",
            "TEAM_ABBREVIATION": "teamTricode",
            "AGE": "age",
            "PLAYER_HEIGHT_INCHES": "heightInches",
            "PLAYER_WEIGHT": "weightLbs",
            "GP": "gp",
            "OREB_PCT": "orebPct",
            "DREB_PCT": "drebPct",
            "USG_PCT": "usgPct",
            "TS_PCT": "tsPct",
            "AST_PCT": "astPct",
        }
    )

    all_p["playerId"] = all_p["playerId"].astype("int64")
    all_p["teamId"] = all_p["teamId"].astype("int64")
    all_p["weightLbs"] = pd.to_numeric(all_p["weightLbs"], errors="coerce").fillna(215.0)
    all_p["heightInches"] = pd.to_numeric(all_p["heightInches"], errors="coerce").fillna(78.0)
    if "minPerGameRaw" in all_p.columns:
        all_p["minPerGame"] = pd.to_numeric(all_p["minPerGameRaw"], errors="coerce").fillna(0.0)
        all_p.drop(columns=["minPerGameRaw"], inplace=True)
    else:
        all_p["minPerGame"] = pd.to_numeric(all_p["minTotal"], errors="coerce").fillna(0.0)
    all_p["minTotal"] = all_p["minPerGame"] * all_p["gp"]
    all_p["netRating"] = pd.to_numeric(all_p["netRating"], errors="coerce").fillna(0.0)
    # Empirical-Bayes shrunk Net Rating (prevents small-sample early-season noise like 120 min -> +22 NetRtg)
    all_p["shrunkNetRating"] = all_p["netRating"] * (all_p["minTotal"] / (all_p["minTotal"] + 450.0))
    all_p["fg3aShare"] = all_p["fg3aPer36"] / np.maximum(all_p["fgaPer36"], 0.5)
    all_p["ftaRate"] = all_p["ftaPer36"] / np.maximum(all_p["fgaPer36"], 0.5)
    all_p["distMilesPer36"] = np.where(
        all_p["minTotal"] > 0, all_p["distMilesTotal"] * 36.0 / all_p["minTotal"], np.nan
    )

    # Merge Draft Combine wingspan/agility/sprint
    merged = all_p.merge(comb_cols, on="playerId", how="left")
    merged["hasCombineWingspan"] = merged["wingspanInches"].notna()
    # Wingspan differential (length above/below height)
    ref_h = merged["combineHeightWoShoes"].fillna(merged["heightInches"] - 1.0)
    merged["wingspanPlusMinus"] = np.where(
        merged["wingspanInches"].notna(),
        merged["wingspanInches"] - ref_h,
        np.nan,
    )

    # Star & rotation tiering per team-season (based on minutes load, usage, and PIE)
    merged["starComposite"] = (
        merged["minPerGame"].clip(0, 38) / 36.0 * 0.45
        + merged["usgPct"].clip(0, 0.40) / 0.28 * 0.30
        + merged["pie"].clip(0, 0.25) / 0.14 * 0.25
    )
    merged["teamStarRank"] = merged.groupby(["seasonYear", "teamId"])["starComposite"].rank(
        ascending=False, method="first"
    )
    merged["isStar"] = (
        ((merged["teamStarRank"] <= 2) & (merged["minPerGame"] >= 24.0) & (merged["gp"] >= 10))
        | ((merged["usgPct"] >= 0.25) & (merged["minPerGame"] >= 27.0) & (merged["pie"] >= 0.125))
    )
    merged["isRotation"] = (merged["minPerGame"] >= 10.0) & (merged["gp"] >= 8)

    merged = _assign_archetypes(merged)

    out_path = PROCESSED_DIR / "player_profiles.parquet"
    merged.to_parquet(out_path, index=False)
    print(
        f"Saved {len(merged)} player-season profiles across {SEASONS} "
        f"(Combine wingspan coverage: {merged['hasCombineWingspan'].mean():.1%}) to {out_path}"
    )
    print("Archetype distribution (2025-26 rotation players):")
    print(merged[(merged["seasonYear"] == "2025-26") & merged["isRotation"]]["archetype"].value_counts())
    return merged


if __name__ == "__main__":
    build_player_profiles()
