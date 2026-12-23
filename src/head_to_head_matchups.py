"""1v1 Head-to-Head NBA Matchup Analysis: Height, Wingspan & Speed Differentials (Player-vs-Player)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.player_profiles import PROCESSED_DIR, RAW_PLAYERS_DIR, STYLE_COLS
from src.substitution_engine import format_height

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"

MATCHUP_FILES = [
    ("2023-24", "matchups_2023.csv"),
    ("2023-24", "matchups_po_2023.csv"),
    ("2024-25", "matchups_2024.csv"),
    ("2024-25", "matchups_po_2024.csv"),
    ("2025-26", "matchups_2025.csv"),
    ("2025-26", "matchups_po_2025.csv"),
]

USE_COLS = [
    "game_id",
    "person_id",
    "matchups_person_id",
    "matchup_minutes_sort",
    "partial_possessions",
    "player_points",
    "matchup_assists",
    "matchup_turnovers",
    "matchup_blocks",
    "matchup_field_goals_made",
    "matchup_field_goals_attempted",
    "matchup_three_pointers_made",
    "matchup_three_pointers_attempted",
    "matchup_free_throws_made",
    "matchup_free_throws_attempted",
    "shooting_fouls",
    "switches_on",
]


def load_all_matchups() -> pd.DataFrame:
    frames = []
    for sy, fn in MATCHUP_FILES:
        p = RAW_DIR / fn
        if not p.exists():
            continue
        df = pd.read_csv(p, usecols=USE_COLS, low_memory=False)
        df["seasonYear"] = sy
        df["isPlayoff"] = "_po_" in fn
        frames.append(df)
    full = pd.concat(frames, ignore_index=True)
    full = full.rename(
        columns={
            "person_id": "defId",
            "matchups_person_id": "offId",
            "matchup_minutes_sort": "matchupSec",
            "partial_possessions": "partialPoss",
            "player_points": "offPts",
            "matchup_turnovers": "matchupTOV",
            "matchup_blocks": "matchupBLK",
            "matchup_field_goals_made": "fgm",
            "matchup_field_goals_attempted": "fga",
            "matchup_three_pointers_made": "fg3m",
            "matchup_three_pointers_attempted": "fg3a",
            "matchup_free_throws_made": "ftm",
            "matchup_free_throws_attempted": "fta",
            "shooting_fouls": "shootingFouls",
        }
    )
    full["defId"] = full["defId"].astype("int64")
    full["offId"] = full["offId"].astype("int64")
    return full[full["partialPoss"] > 0].reset_index(drop=True)


def analyze_head_to_head_size_length() -> dict:
    """Measure true 1v1 player-vs-player size, wingspan, and speed matchup effects."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    m = load_all_matchups()
    prof = pd.read_parquet(PROCESSED_DIR / "player_profiles.parquet")

    # Biometric & style lookup by (seasonYear, playerId)
    z_cols = [f"z_{c}" for c in STYLE_COLS]
    p_cols = ["seasonYear", "playerId", "playerName", "teamTricode", "archetype", "heightInches", "wingspanInches", "wingspanPlusMinus", "avgSpeed", "usgPct", "defRating", "netRating"] + z_cols
    p_sub = prof[p_cols].drop_duplicates(["seasonYear", "playerId"])

    # Aggregate 1v1 matchups across each (seasonYear, defId, offId) OR overall (defId, offId)
    # First attach offender baselines per seasonYear so we control for WHO the offensive player is!
    off_base = (
        m.groupby(["seasonYear", "offId"], as_index=False)
        .agg(
            offTotPoss=("partialPoss", "sum"),
            offTotPts=("offPts", "sum"),
            offTotFGM=("fgm", "sum"),
            offTotFGA=("fga", "sum"),
            offTot3PM=("fg3m", "sum"),
            offTot3PA=("fg3a", "sum"),
            offTotTOV=("matchupTOV", "sum"),
            offTotFouls=("shootingFouls", "sum"),
        )
    )
    off_base["offBaseEFG"] = (off_base["offTotFGM"] + 0.5 * off_base["offTot3PM"]) / off_base["offTotFGA"].clip(lower=1)
    off_base["offBasePts100"] = off_base["offTotPts"] * 100.0 / off_base["offTotPoss"].clip(lower=1)

    # Aggregate at (seasonYear, defId, offId) level for fast, clean joins
    pairs = (
        m.groupby(["seasonYear", "defId", "offId"], as_index=False)
        .agg(
            games=("game_id", "nunique"),
            matchupSec=("matchupSec", "sum"),
            partialPoss=("partialPoss", "sum"),
            offPts=("offPts", "sum"),
            fgm=("fgm", "sum"),
            fga=("fga", "sum"),
            fg3m=("fg3m", "sum"),
            fg3a=("fg3a", "sum"),
            ftm=("ftm", "sum"),
            fta=("fta", "sum"),
            tov=("matchupTOV", "sum"),
            blk=("matchupBLK", "sum"),
            shootingFouls=("shootingFouls", "sum"),
            switchesOn=("switches_on", "sum"),
        )
    )

    pairs = pairs.merge(off_base[["seasonYear", "offId", "offBaseEFG", "offBasePts100", "offTotFGA"]], on=["seasonYear", "offId"], how="left")

    # Join defender and offender biometrics
    def_bio = p_sub.rename(
        columns={c: f"def_{c}" if c not in ("seasonYear", "playerId") else c for c in p_sub.columns}
    ).rename(columns={"playerId": "defId"})
    off_bio = p_sub.rename(
        columns={c: f"off_{c}" if c not in ("seasonYear", "playerId") else c for c in p_sub.columns}
    ).rename(columns={"playerId": "offId"})

    pairs = pairs.merge(def_bio, on=["seasonYear", "defId"], how="inner").merge(off_bio, on=["seasonYear", "offId"], how="inner")

    # Filter to established offensive scorers (>= 150 FGA) for stable expected eFG baseline
    pairs = pairs[pairs["offTotFGA"] >= 150].copy()

    # Exact 1v1 physical differentials (Defender - Offender: positive means DEFENDER is taller/longer/faster)
    pairs["defHeightAdvIn"] = pairs["def_heightInches"] - pairs["off_heightInches"]
    pairs["defWingspanAdvIn"] = pairs["def_wingspanInches"] - pairs["off_wingspanInches"]
    pairs["defSpeedAdvMph"] = pairs["def_avgSpeed"] - pairs["off_avgSpeed"]

    # Style similarity 1v1 (cosine similarity between defender & offender skill vectors)
    Z_def = pairs[[f"def_{c}" for c in z_cols]].fillna(0.0).to_numpy()
    Z_off = pairs[[f"off_{c}" for c in z_cols]].fillna(0.0).to_numpy()
    norms = np.maximum(np.linalg.norm(Z_def, axis=1) * np.linalg.norm(Z_off, axis=1), 1e-8)
    pairs["styleSim1v1"] = np.sum(Z_def * Z_off, axis=1) / norms
    pairs["sameArchetype1v1"] = pairs["def_archetype"] == pairs["off_archetype"]

    # Actual vs Offender-Baseline 1v1 metrics
    pairs["efgMadeWeighted"] = pairs["fgm"] + 0.5 * pairs["fg3m"]
    pairs["expEfgWeighted"] = pairs["fga"] * pairs["offBaseEFG"]
    pairs["expPts"] = pairs["partialPoss"] * (pairs["offBasePts100"] / 100.0)

    def _agg_buckets(df_in: pd.DataFrame, group_col: str) -> pd.DataFrame:
        rows = []
        for b, g in df_in.groupby(group_col, observed=True):
            poss = float(g["partialPoss"].sum())
            fga = float(g["fga"].sum())
            if poss < 500 or fga < 100:
                continue
            pts100 = float(g["offPts"].sum()) * 100.0 / poss
            exp_pts100 = float(g["expPts"].sum()) * 100.0 / poss
            efg = float(g["efgMadeWeighted"].sum()) / fga
            exp_efg = float(g["expEfgWeighted"].sum()) / fga
            fg3a = float(g["fg3a"].sum())
            fg3_pct = float(g["fg3m"].sum()) / max(1.0, fg3a)
            blk_pct = float(g["blk"].sum()) / fga
            foul_100 = float(g["shootingFouls"].sum()) * 100.0 / poss
            tov_100 = float(g["tov"].sum()) * 100.0 / poss
            rows.append(
                {
                    "bucket": str(b),
                    "pairSeasons": int(len(g)),
                    "partialPoss": round(poss, 0),
                    "fga": int(fga),
                    "ptsPer100Poss": round(pts100, 2),
                    "pts100VsOffBase": round(pts100 - exp_pts100, 2),
                    "efgPct": round(efg, 4),
                    "efgVsOffBase": round(efg - exp_efg, 4),
                    "fg3Pct": round(fg3_pct, 4),
                    "blkPerFGA": round(blk_pct, 4),
                    "foulsPer100": round(foul_100, 2),
                    "tovPer100": round(tov_100, 2),
                }
            )
        return pd.DataFrame(rows)

    # 1. Pure 1v1 Height Advantage (Defender - Offender) across ALL matchups & SAME-TYPE matchups
    pairs["defHeightBucket"] = pd.cut(
        pairs["defHeightAdvIn"],
        bins=[-20, -3.5, -1.5, 1.5, 3.5, 20],
        labels=["Def Shorter (≤ -4\")", "Def Slightly Shorter (-2 to -3\")", "Same Height (±1\")", "Def Taller (+2 to +3\")", "Def Much Taller (+4\"+)"],
    )
    h_all_df = _agg_buckets(pairs, "defHeightBucket")

    # 2. Pure 1v1 Wingspan Advantage (where BOTH players have Combine wingspans!)
    w_pairs = pairs.dropna(subset=["defWingspanAdvIn"]).copy()
    w_pairs["defWingspanBucket"] = pd.cut(
        w_pairs["defWingspanAdvIn"],
        bins=[-25, -4.0, -1.5, 1.5, 4.0, 25],
        labels=["Def Shorter Wingspan (≤ -4\")", "Def Slightly Shorter (-1.5 to -4\")", "Even Wingspan (±1.5\")", "Def Longer (+1.5 to +4\")", "Def Much Longer (+4\"+)"],
    )
    w_all_df = _agg_buckets(w_pairs, "defWingspanBucket")

    # 3. THE EXACT USER HYPOTHESIS TEST (1v1 Same-Type / Similar-Speed Matchup):
    #    Compare Same-Type defenders (styleSim >= 0.45 or |hDiff| <= 4") who are:
    #    - Taller (+2"+) AND Not Slower (defSpeed >= offSpeed - 0.06)
    #    - Longer Wingspan (+2.5"+) AND Not Slower
    #    - vs Shorter (-2"-)
    same_type = pairs[(pairs["styleSim1v1"] >= 0.45) | (pairs["defHeightAdvIn"].abs() <= 4.0)].copy()

    def _same_type_tier(df_s: pd.DataFrame) -> pd.Series:
        h = df_s["defHeightAdvIn"].to_numpy()
        w = df_s["defWingspanAdvIn"].to_numpy()
        spd = df_s["defSpeedAdvMph"].fillna(0.0).to_numpy()
        out = np.full(len(df_s), "Same Size (±1.5\")", dtype=object)
        taller_fast = ((h >= 2.0) | (~np.isnan(w) & (w >= 2.5))) & (spd >= -0.06)
        taller_slow = ((h >= 2.0) | (~np.isnan(w) & (w >= 2.5))) & (spd < -0.06)
        shorter = (h <= -2.0) | (~np.isnan(w) & (w <= -2.5))
        out[shorter] = "Defender Undersized / Short Wingspan"
        out[taller_slow] = "Defender Taller/Longer BUT Slower"
        out[taller_fast] = "Defender Taller/Longer & NOT Slower"
        return pd.Series(out, index=df_s.index)

    same_type["matchupTier"] = _same_type_tier(same_type)
    same_type_df = _agg_buckets(same_type, "matchupTier")

    # 4. Player-Specific 1v1 Vulnerability & Lockdown Profiles (across 2023-26)
    #    A) Defenders: how well do they guard vs offender baseline, AND specifically when guarding taller vs shorter scorers?
    def_agg = (
        pairs.groupby("defId", as_index=False)
        .agg(
            defPoss=("partialPoss", "sum"),
            defFGA=("fga", "sum"),
            ptsAllowed=("offPts", "sum"),
            expPtsAllowed=("expPts", "sum"),
            efgAllowedW=("efgMadeWeighted", "sum"),
            expEfgAllowedW=("expEfgWeighted", "sum"),
            blk=("blk", "sum"),
            tov=("tov", "sum"),
        )
    )
    def_agg = def_agg[def_agg["defPoss"] >= 2000].copy()
    def_agg["defPts100VsOffBase"] = (def_agg["ptsAllowed"] - def_agg["expPtsAllowed"]) * 100.0 / def_agg["defPoss"]
    def_agg["defEfgVsOffBase"] = (def_agg["efgAllowedW"] - def_agg["expEfgAllowedW"]) / def_agg["defFGA"].clip(lower=1)
    def_agg["defBlkPerFGA"] = def_agg["blk"] / def_agg["defFGA"].clip(lower=1)

    # Also compute each defender's split when facing TALLER scorers (defHeightAdvIn <= -2.0)
    tall_opp = pairs[pairs["defHeightAdvIn"] <= -2.0].groupby("defId", as_index=False).agg(
        vsTallerPoss=("partialPoss", "sum"),
        vsTallerFGA=("fga", "sum"),
        vsTallerPts=("offPts", "sum"),
        vsTallerExpPts=("expPts", "sum"),
        vsTallerEfgW=("efgMadeWeighted", "sum"),
        vsTallerExpEfgW=("expEfgWeighted", "sum"),
    )
    tall_opp["vsTallerPts100Delta"] = (tall_opp["vsTallerPts"] - tall_opp["vsTallerExpPts"]) * 100.0 / tall_opp["vsTallerPoss"].clip(lower=1)
    tall_opp["vsTallerEfgDelta"] = (tall_opp["vsTallerEfgW"] - tall_opp["vsTallerExpEfgW"]) / tall_opp["vsTallerFGA"].clip(lower=1)

    # Also compute each defender's split when they have length edge (defHeightAdvIn >= 2.0)
    short_opp = pairs[pairs["defHeightAdvIn"] >= 2.0].groupby("defId", as_index=False).agg(
        vsShorterPoss=("partialPoss", "sum"),
        vsShorterFGA=("fga", "sum"),
        vsShorterPts=("offPts", "sum"),
        vsShorterExpPts=("expPts", "sum"),
        vsShorterEfgW=("efgMadeWeighted", "sum"),
        vsShorterExpEfgW=("expEfgWeighted", "sum"),
    )
    short_opp["vsShorterPts100Delta"] = (short_opp["vsShorterPts"] - short_opp["vsShorterExpPts"]) * 100.0 / short_opp["vsShorterPoss"].clip(lower=1)
    short_opp["vsShorterEfgDelta"] = (short_opp["vsShorterEfgW"] - short_opp["vsShorterExpEfgW"]) / short_opp["vsShorterFGA"].clip(lower=1)

    latest_p = (
        prof.sort_values("seasonYear")
        .drop_duplicates("playerId", keep="last")[
            ["playerId", "playerName", "teamTricode", "archetype", "heightInches", "wingspanInches", "wingspanPlusMinus", "avgSpeed"]
        ]
    )
    def_cards = (
        def_agg.merge(tall_opp[["defId", "vsTallerPoss", "vsTallerFGA", "vsTallerPts100Delta", "vsTallerEfgDelta"]], on="defId", how="left")
        .merge(short_opp[["defId", "vsShorterPoss", "vsShorterFGA", "vsShorterPts100Delta", "vsShorterEfgDelta"]], on="defId", how="left")
        .merge(latest_p, left_on="defId", right_on="playerId", how="inner")
    )
    def_cards["heightFmt"] = def_cards["heightInches"].map(format_height)
    def_cards.to_parquet(PROCESSED_DIR / "h2h_defender_cards.parquet", index=False)

    # B) Offensive Scorers: how much better do they score vs SHORTER defenders (defHeightAdvIn <= -2.0) vs TALLER defenders (defHeightAdvIn >= 2.0)?
    off_short_def = pairs[pairs["defHeightAdvIn"] <= -2.0].groupby("offId", as_index=False).agg(
        vsShortDefPoss=("partialPoss", "sum"),
        vsShortDefFGA=("fga", "sum"),
        vsShortDefPts=("offPts", "sum"),
        vsShortDefEfgW=("efgMadeWeighted", "sum"),
    )
    off_tall_def = pairs[pairs["defHeightAdvIn"] >= 2.0].groupby("offId", as_index=False).agg(
        vsTallDefPoss=("partialPoss", "sum"),
        vsTallDefFGA=("fga", "sum"),
        vsTallDefPts=("offPts", "sum"),
        vsTallDefEfgW=("efgMadeWeighted", "sum"),
    )
    off_cards = off_short_def.merge(off_tall_def, on="offId", how="inner").merge(
        latest_p, left_on="offId", right_on="playerId", how="inner"
    )
    off_cards = off_cards[(off_cards["vsShortDefFGA"] >= 120) & (off_cards["vsTallDefFGA"] >= 100)].copy()
    off_cards["efgVsShortDef"] = off_cards["vsShortDefEfgW"] / off_cards["vsShortDefFGA"]
    off_cards["efgVsTallDef"] = off_cards["vsTallDefEfgW"] / off_cards["vsTallDefFGA"]
    off_cards["pts100VsShortDef"] = off_cards["vsShortDefPts"] * 100.0 / off_cards["vsShortDefPoss"].clip(lower=1)
    off_cards["pts100VsTallDef"] = off_cards["vsTallDefPts"] * 100.0 / off_cards["vsTallDefPoss"].clip(lower=1)
    off_cards["sizeMismatchEfgBoost"] = off_cards["efgVsShortDef"] - off_cards["efgVsTallDef"]
    off_cards["sizeMismatchPts100Boost"] = off_cards["pts100VsShortDef"] - off_cards["pts100VsTallDef"]
    off_cards["heightFmt"] = off_cards["heightInches"].map(format_height)
    off_cards.to_parquet(PROCESSED_DIR / "h2h_offender_cards.parquet", index=False)

    # Save aggregated 1v1 career pair table (across 2023-26) for instant interactive head-to-head lookup!
    career_pairs = (
        pairs.groupby(["defId", "def_playerName", "def_teamTricode", "def_archetype", "def_heightInches", "def_wingspanInches", "def_avgSpeed",
                        "offId", "off_playerName", "off_teamTricode", "off_archetype", "off_heightInches", "off_wingspanInches", "off_avgSpeed"],
                       as_index=False, dropna=False)
        .agg(
            games=("games", "sum"),
            matchupSec=("matchupSec", "sum"),
            partialPoss=("partialPoss", "sum"),
            offPts=("offPts", "sum"),
            expPts=("expPts", "sum"),
            fgm=("fgm", "sum"),
            fga=("fga", "sum"),
            fg3m=("fg3m", "sum"),
            fg3a=("fg3a", "sum"),
            tov=("tov", "sum"),
            blk=("blk", "sum"),
            shootingFouls=("shootingFouls", "sum"),
            styleSim1v1=("styleSim1v1", "mean"),
        )
    )
    career_pairs["defHeightAdvIn"] = career_pairs["def_heightInches"] - career_pairs["off_heightInches"]
    career_pairs["defWingspanAdvIn"] = career_pairs["def_wingspanInches"] - career_pairs["off_wingspanInches"]
    career_pairs["defSpeedAdvMph"] = career_pairs["def_avgSpeed"] - career_pairs["off_avgSpeed"]
    career_pairs["ptsPer100Poss"] = career_pairs["offPts"] * 100.0 / career_pairs["partialPoss"].clip(lower=1)
    career_pairs["efgPct"] = (career_pairs["fgm"] + 0.5 * career_pairs["fg3m"]) / career_pairs["fga"].clip(lower=1)
    career_pairs.to_parquet(PROCESSED_DIR / "h2h_career_pairs.parquet", index=False)

    # Top outlier defender lists
    cooked_by_taller = def_cards[def_cards["vsTallerFGA"] >= 120].sort_values("vsTallerEfgDelta", ascending=False).head(12)
    perim_cooked_by_taller = def_cards[(def_cards["vsTallerFGA"] >= 200) & (def_cards["heightInches"] <= 79)].sort_values("vsTallerEfgDelta", ascending=False).head(15)
    length_lockdown = def_cards[(def_cards["vsShorterFGA"] >= 120) & (def_cards["heightInches"] >= 76)].sort_values("defEfgVsOffBase", ascending=True).head(15)
    size_hunters = off_cards.sort_values("sizeMismatchEfgBoost", ascending=False).head(15)

    summary = {
        "total_pair_seasons": int(len(pairs)),
        "total_partial_poss": round(float(pairs["partialPoss"].sum()), 0),
        "height_1v1_outcomes": h_all_df.to_dict("records"),
        "wingspan_1v1_outcomes": w_all_df.to_dict("records"),
        "same_type_length_speed_1v1": same_type_df.to_dict("records"),
        "defenders_vulnerable_to_taller": cooked_by_taller[["playerName", "teamTricode", "heightFmt", "wingspanInches", "avgSpeed", "vsTallerFGA", "vsTallerEfgDelta", "vsTallerPts100Delta"]].round(4).to_dict("records"),
        "perimeter_defenders_vulnerable_to_taller": perim_cooked_by_taller[["playerName", "teamTricode", "heightFmt", "wingspanInches", "avgSpeed", "vsTallerFGA", "vsTallerEfgDelta", "vsTallerPts100Delta"]].round(4).to_dict("records"),
        "length_lockdown_defenders": length_lockdown[["playerName", "teamTricode", "heightFmt", "wingspanInches", "avgSpeed", "defFGA", "defEfgVsOffBase", "defPts100VsOffBase", "defBlkPerFGA"]].round(4).to_dict("records"),
        "offenders_hunting_shorter_defs": size_hunters[["playerName", "teamTricode", "heightFmt", "wingspanInches", "efgVsShortDef", "efgVsTallDef", "sizeMismatchEfgBoost", "sizeMismatchPts100Boost"]].round(4).to_dict("records"),
    }
    with open(REPORTS_DIR / "h2h_matchup_findings.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Analyzed {len(pairs)} 1v1 defender-offender season pairs ({summary['total_partial_poss']:.0f} partial possessions)")
    print("\n=== 1. 1v1 HEIGHT DIFFERENTIAL (Defender - Offender) VS OFFENDER BASELINE ===")
    print(h_all_df.to_string(index=False))
    print("\n=== 2. 1v1 WINGSPAN DIFFERENTIAL (Defender - Offender) VS OFFENDER BASELINE ===")
    print(w_all_df.to_string(index=False))
    print("\n=== 3. SAME-TYPE 1v1 LENGTH + SPEED TEST (USER HYPOTHESIS) ===")
    print(same_type_df.to_string(index=False))
    print("\n=== 4. DEFENDERS MOST EXPLOITED BY TALLER SCORERS (1v1 eFG vs Off Baseline) ===")
    print(cooked_by_taller[["playerName", "teamTricode", "heightFmt", "wingspanInches", "vsTallerFGA", "vsTallerEfgDelta", "vsTallerPts100Delta"]].round(3).to_string(index=False))
    print("\n=== 5. TOP 1v1 LOCKDOWN DEFENDERS (vs Offender Baseline) ===")
    print(length_lockdown[["playerName", "teamTricode", "heightFmt", "wingspanInches", "avgSpeed", "defFGA", "defEfgVsOffBase", "defPts100VsOffBase"]].round(3).to_string(index=False))
    print("\n=== 6. SCORERS WHO PUNISH SHORTER DEFENDERS MOST (vs Shorter - vs Taller Def) ===")
    print(size_hunters[["playerName", "teamTricode", "heightFmt", "efgVsShortDef", "efgVsTallDef", "sizeMismatchEfgBoost", "sizeMismatchPts100Boost"]].round(3).to_string(index=False))
    return summary


if __name__ == "__main__":
    analyze_head_to_head_size_length()
