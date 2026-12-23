"""Backtest opponent star-resting windows, Gatorade freshness, and physical-mismatch stints across 3,916 games."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.fatigue_gatorade import compute_gatorade_score
from src.player_profiles import PROCESSED_DIR
from src.substitution_engine import SubstitutionAdvisor

REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"


def run_substitution_backtest() -> dict:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    stints = pd.read_parquet(PROCESSED_DIR / "stints.parquet")
    pstints = pd.read_parquet(PROCESSED_DIR / "player_stints.parquet")
    prof = pd.read_parquet(PROCESSED_DIR / "player_profiles.parquet")
    resilience = pd.read_parquet(PROCESSED_DIR / "player_stamina_resilience.parquet")

    # Lookup dict for (seasonYear, playerId) -> biometric & impact fields
    p_map = prof.set_index(["seasonYear", "playerId"])[
        ["netRating", "isStar", "heightInches", "wingspanInches", "avgSpeed", "age", "usgPct"]
    ].to_dict("index")

    def _agg_lineup(season_col, lineups_col):
        nets, stars, hs, ws, spds = [], [], [], [], []
        for sy, lu in zip(season_col, lineups_col):
            pids = [int(x) for x in lu.split("|")]
            nv, hv, wv, sv = [], [], [], []
            sc = 0
            for p in pids:
                rec = p_map.get((sy, p))
                if rec is None:
                    continue
                nv.append(rec["netRating"])
                hv.append(rec["heightInches"])
                if pd.notna(rec["wingspanInches"]):
                    wv.append(rec["wingspanInches"])
                if pd.notna(rec["avgSpeed"]):
                    sv.append(rec["avgSpeed"])
                if rec["isStar"]:
                    sc += 1
            nets.append(np.mean(nv) if nv else 0.0)
            stars.append(sc)
            hs.append(np.mean(hv) if hv else 78.0)
            ws.append(np.mean(wv) if wv else np.nan)
            spds.append(np.mean(sv) if sv else 4.25)
        return np.array(nets), np.array(stars), np.array(hs), np.array(ws), np.array(spds)

    hn, hst, hh, hw, hsp = _agg_lineup(stints["seasonYear"], stints["homeLineup"])
    an, ast, ah, aw, asp = _agg_lineup(stints["seasonYear"], stints["awayLineup"])

    stints["homeLineupNet"] = hn
    stints["awayLineupNet"] = an
    stints["homeStarsOn"] = hst
    stints["awayStarsOn"] = ast
    stints["homeAvgH"] = hh
    stints["awayAvgH"] = ah
    stints["homeAvgW"] = hw
    stints["awayAvgW"] = aw
    stints["homeAvgSpd"] = hsp
    stints["awayAvgSpd"] = asp

    # Lineup Gatorade estimate at stint start
    stints["homeGatStart"] = compute_gatorade_score(stints["homeAvgContSecStart"], stints["homeAvgCumSecStart"], 0.0)
    stints["awayGatStart"] = compute_gatorade_score(stints["awayAvgContSecStart"], stints["awayAvgCumSecStart"], 0.0)

    # Filter non-garbage time (|margin| <= 18) and >= 2 possessions
    stints["marginStartAbs"] = (stints["homeScoreStart"] - stints["awayScoreStart"]).abs()
    valid = stints[(stints["possessions"] >= 2) & (stints["marginStartAbs"] <= 18)].copy()
    valid["actualHomeNet100"] = valid["homeNetPts"] * 100.0 / valid["possessions"]
    valid["expDiff"] = valid["homeLineupNet"] - valid["awayLineupNet"] + 2.0  # include ~+2.0 HCA baseline
    valid["residHomeNet100"] = valid["actualHomeNet100"] - valid["expDiff"]
    valid["homeEFG"] = (valid["homeFGM"] + 0.5 * valid["home3PM"]) / valid["homeFGA"].clip(lower=1)
    valid["awayEFG"] = (valid["awayFGM"] + 0.5 * valid["away3PM"]) / valid["awayFGA"].clip(lower=1)
    valid["efgDiff"] = valid["homeEFG"] - valid["awayEFG"]

    # 1. Star-Resting Window Matrix (homeStarsOn>0 vs ==0) x (awayStarsOn>0 vs ==0)
    valid["homeHasStar"] = np.where(valid["homeStarsOn"] >= 1, "Own Star(s) On", "Own Stars Off")
    valid["awayHasStar"] = np.where(valid["awayStarsOn"] >= 1, "Opp Star(s) On", "Opp Stars Resting")
    star_rows = []
    for (hs_lbl, as_lbl), g in valid.groupby(["homeHasStar", "awayHasStar"]):
        w = g["possessions"].to_numpy()
        star_rows.append(
            {
                "ownStarState": hs_lbl,
                "oppStarState": as_lbl,
                "stints": int(len(g)),
                "possessions": int(w.sum()),
                "homeNet100": round(float(np.average(g["actualHomeNet100"], weights=w)), 2),
                "efgDiff": round(float(np.average(g["efgDiff"], weights=w)), 4),
            }
        )
    star_df = pd.DataFrame(star_rows)

    # 2. Physical Length-Without-Speed-Loss Validation (home vs away)
    valid["heightDiff"] = valid["homeAvgH"] - valid["awayAvgH"]
    valid["wingspanDiff"] = valid["homeAvgW"] - valid["awayAvgW"]
    valid["speedDiff"] = valid["homeAvgSpd"] - valid["awayAvgSpd"]

    def _phys_bucket(row):
        h = row["heightDiff"]
        s = row["speedDiff"]
        if h >= 1.5 and s >= -0.04:
            return "Taller (+1.5\"+) & Not Slower"
        if h <= -1.5 and s <= 0.04:
            return "Shorter (-1.5\"-) & Not Faster"
        return "Balanced / Mixed Tradeoff"

    valid["physBucket"] = [
        "Taller (+1.5\"+) & Not Slower" if (h >= 1.5 and s >= -0.04) else (
            "Shorter (-1.5\"-) & Not Faster" if (h <= -1.5 and s <= 0.04) else "Balanced / Mixed"
        )
        for h, s in zip(valid["heightDiff"], valid["speedDiff"])
    ]
    phys_rows = []
    for b, g in valid.groupby("physBucket"):
        w = g["possessions"].to_numpy()
        phys_rows.append(
            {
                "physicalMatchup": b,
                "stints": int(len(g)),
                "possessions": int(w.sum()),
                "actualHomeNet100": round(float(np.average(g["actualHomeNet100"], weights=w)), 2),
                "talentAdjResidNet100": round(float(np.average(g["residHomeNet100"], weights=w)), 2),
                "efgDiff": round(float(np.average(g["efgDiff"], weights=w)), 4),
            }
        )
    phys_df = pd.DataFrame(phys_rows)

    # 3. Empirical Best "Star-Resting Punishers" in 2025-26 (players who dominate when opp stars sit)
    stint_opp_stars = stints[["gameId", "stintIdx", "homeStarsOn", "awayStarsOn"]].copy()
    ps25 = pstints[(pstints["seasonYear"] == "2025-26") & (pstints["teamMarginStart"].abs() <= 18)].merge(
        stint_opp_stars, on=["gameId", "stintIdx"], how="left"
    )
    ps25["oppStarsOn"] = np.where(ps25["isHome"] == 1, ps25["awayStarsOn"], ps25["homeStarsOn"])
    opp_off = (
        ps25[ps25["oppStarsOn"] == 0]
        .groupby("playerId", as_index=False)
        .agg(possOppStarsOff=("possessions", "sum"), pmOppStarsOff=("plusMinus", "sum"))
    )
    opp_on = (
        ps25[ps25["oppStarsOn"] >= 1]
        .groupby("playerId", as_index=False)
        .agg(possOppStarsOn=("possessions", "sum"), pmOppStarsOn=("plusMinus", "sum"))
    )
    p25_prof = prof[prof["seasonYear"] == "2025-26"][
        ["playerId", "playerName", "teamTricode", "archetype", "isStar", "minPerGame", "netRating", "heightInches", "wingspanInches", "avgSpeed"]
    ]
    punishers = p25_prof.merge(opp_off, on="playerId", how="inner").merge(opp_on, on="playerId", how="inner")
    punishers = punishers[(punishers["possOppStarsOff"] >= 200) & (punishers["possOppStarsOn"] >= 300)].copy()
    # Empirical Bayes shrunk Net Rating vs oppStarsOff (prior = 0, weight = 150 poss)
    punishers["rawNetOppStarsOff"] = punishers["pmOppStarsOff"] * 100.0 / punishers["possOppStarsOff"]
    punishers["rawNetOppStarsOn"] = punishers["pmOppStarsOn"] * 100.0 / punishers["possOppStarsOn"]
    punishers["shrunkNetOppStarsOff"] = (punishers["pmOppStarsOff"] * 100.0) / (punishers["possOppStarsOff"] + 150.0)
    punishers["starOffLift"] = punishers["rawNetOppStarsOff"] - punishers["rawNetOppStarsOn"]
    punishers = punishers.sort_values("shrunkNetOppStarsOff", ascending=False).reset_index(drop=True)
    punishers.to_parquet(PROCESSED_DIR / "player_star_off_performance_25_26.parquet", index=False)

    # 4. Real 2026-27 Physical Mismatch Showcase & Substitution Advisor Demo
    adv = SubstitutionAdvisor(prof, resilience)
    mismatch_examples = {}
    for t1, t2 in [("OKC", "BOS"), ("DEN", "GSW"), ("NYK", "CLE")]:
        mm = adv.find_physical_mismatch_targets("2026-27", t1, t2)
        mismatch_examples[f"{t1}_vs_{t2}"] = mm.head(5).to_dict("records") if not mm.empty else []

    # Simulate a Q2 Star-Resting + Physical Mismatch live scenario in 2026-27 (OKC vs BOS)
    okc_r = adv.get_team_roster("2026-27", "OKC", rotation_only=True)
    bos_r = adv.get_team_roster("2026-27", "BOS", rotation_only=True)
    demo_rec = {}
    if len(okc_r) >= 7 and len(bos_r) >= 7:
        # Suppose OKC has 1 star + 4 rotation players on court (2 of whom are fatigued at 10m continuous, 28m cum)
        okc_on = okc_r["playerId"].iloc[[1, 3, 4, 5, 6]].astype(int).tolist()
        # Suppose BOS is resting its stars (pick non-stars)
        bos_non_stars = bos_r[~bos_r["isStar"]]
        bos_on = (bos_non_stars if len(bos_non_stars) >= 5 else bos_r)["playerId"].head(5).astype(int).tolist()
        fat_state = {
            okc_on[0]: {"contSec": 580.0, "cumSec": 1560.0, "recentBenchSec": 0.0},  # Redline!
            okc_on[2]: {"contSec": 480.0, "cumSec": 1320.0, "recentBenchSec": 0.0},  # Fatigued!
            bos_on[0]: {"contSec": 540.0, "cumSec": 1440.0, "recentBenchSec": 0.0},
        }
        res_demo = adv.recommend_substitutions(
            season_year="2026-27",
            own_team="OKC",
            opp_team="BOS",
            own_on_ids=okc_on,
            opp_on_ids=bos_on,
            player_fatigue_state=fat_state,
            recent_opp_sub_in_id=bos_on[-1],
            game_period=2,
            clock_sec=320.0,
            score_margin=-2,
        )
        demo_rec = {
            "context": res_demo["context"],
            "top_5_swaps": res_demo["topSubInRecommendations"].head(5).to_dict("records"),
        }

    summary = {
        "star_resting_matrix": star_df.to_dict("records"),
        "physical_mismatch_stints": phys_df.to_dict("records"),
        "top_star_off_punishers_25_26": punishers.head(15).round(3).to_dict("records"),
        "top_bench_star_off_punishers_25_26": punishers[~punishers["isStar"]].head(15).round(3).to_dict("records"),
        "mismatch_examples_26_27": mismatch_examples,
        "live_substitution_demo_26_27": demo_rec,
    }
    with open(REPORTS_DIR / "substitution_backtest.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== 1. STAR-RESTING WINDOW MATRIX (Non-Garbage 5v5 Stints) ===")
    print(star_df.to_string(index=False))
    print("\n=== 2. PHYSICAL LENGTH WITHOUT SPEED LOSS (Non-Garbage Stints) ===")
    print(phys_df.to_string(index=False))
    print("\n=== 3. TOP BENCH/ROLE PLAYERS WHEN OPPONENT RESTS STARS (2025-26) ===")
    print(
        punishers[~punishers["isStar"]][
            ["playerName", "teamTricode", "archetype", "possOppStarsOff", "rawNetOppStarsOff", "rawNetOppStarsOn", "starOffLift"]
        ]
        .head(12)
        .round(2)
        .to_string(index=False)
    )
    print("\n=== 4. 2026-27 PHYSICAL MISMATCH EXAMPLES (OKC vs BOS: Same-Type, Taller/Longer, Not Slower) ===")
    if mismatch_examples.get("OKC_vs_BOS"):
        print(pd.DataFrame(mismatch_examples["OKC_vs_BOS"])[
            ["ownPlayer", "ownHeight", "ownWingspanIn", "ownSpeed", "oppPlayer", "oppHeight", "oppWingspanIn", "oppSpeed", "styleSimilarity", "heightAdvIn", "wingspanAdvIn", "speedDiffMph"]
        ].to_string(index=False))
    print("\n=== 5. LIVE 2026-27 SUBSTITUTION DEMO (OKC vs BOS Q2 Star-Resting Window) ===")
    if demo_rec:
        print("Context:", demo_rec["context"])
        print(pd.DataFrame(demo_rec["top_5_swaps"])[
            ["subIn", "subInGatorade", "subOut", "subOutGatorade", "estNetSwing100", "rationale"]
        ].to_string(index=False))

    return summary


if __name__ == "__main__":
    run_substitution_backtest()
