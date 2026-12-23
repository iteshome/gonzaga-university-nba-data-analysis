"""Comprehensive evaluation, calibration checks, scenario walkthroughs, and strategy backtests."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from src.models import MODELS_DIR, PROCESSED_DIR, WP_FEATURES, EndGameRecommender, add_wp_features

REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"


def run_evaluation() -> dict:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    poss_df = pd.read_parquet(PROCESSED_DIR / "clutch_possessions.parquet")
    wp_gam = joblib.load(MODELS_DIR / "wp_spline_gam.joblib")
    wp_lr = joblib.load(MODELS_DIR / "wp_logreg.joblib")

    rec = EndGameRecommender(poss_df, wp_gam, wp_lr)
    df = rec.df

    # 1. Competitive-game (absMargin <= 10 & <= 5) calibration & accuracy on temporal holdouts + full dataset
    subset_metrics = {}
    for split_name, mask in [
        ("all_games", pd.Series(True, index=df.index)),
        ("holdout_po_25_26", df["season"] == "2025-26_po"),
        ("holdout_live_26_27", df["season"] == "2026-27_live"),
    ]:
        for cap in [None, 10, 5]:
            m = mask if cap is None else (mask & (df["absMarginStart"] <= cap))
            sub = df[m]
            if len(sub) < 50:
                continue
            probs = sub["predOffWP"].to_numpy()
            y = sub["offWon"].to_numpy()
            key = f"{split_name}_margin_{'all' if cap is None else f'le{cap}'}"
            subset_metrics[key] = {
                "n_poss": int(len(sub)),
                "n_games": int(sub["gameId"].nunique()),
                "log_loss": round(float(log_loss(y, probs)), 4),
                "brier": round(float(brier_score_loss(y, probs)), 4),
                "roc_auc": round(float(roc_auc_score(y, probs)), 4),
                "mean_pred_wp": round(float(probs.mean()), 4),
                "actual_win_rate": round(float(y.mean()), 4),
            }

    # Calibration deciles on competitive clutch (absMargin <= 10)
    comp = df[df["absMarginStart"] <= 10].copy()
    comp["wp_bin"] = pd.qcut(comp["predOffWP"], q=10, duplicates="drop")
    cal_table = (
        comp.groupby("wp_bin", observed=True)
        .agg(
            n=("offWon", "count"),
            mean_pred=("predOffWP", "mean"),
            actual_rate=("offWon", "mean"),
        )
        .reset_index()
    )
    cal_table["wp_bin"] = cal_table["wp_bin"].astype(str)

    # 2. Comeback & Lead-Protection Empirical Study (Last 5:00)
    # Take one snapshot per game near the 5:00 mark (first clutch possession in 240..300s)
    snap5 = (
        df[(df["period"] == 4) & (df["startClock"] >= 240) & (df["startClock"] <= 300)]
        .sort_values(["gameId", "startClock"], ascending=[True, False])
        .drop_duplicates("gameId", keep="first")
        .copy()
    )
    comeback_rates = []
    for lo, hi in [(1, 3), (4, 6), (7, 9), (10, 12), (13, 16)]:
        s = snap5[(snap5["absMarginStart"] >= lo) & (snap5["absMarginStart"] <= hi)]
        if len(s) == 0:
            continue
        # offWon is for the team on offense at ~5:00; compute trailing team comeback rate
        trailing_won = np.where(s["marginOffStart"] < 0, s["offWon"], 1 - s["offWon"])
        comeback_rates.append(
            {
                "deficit_bucket_at_5m": f"{lo}-{hi} pts",
                "games": int(len(s)),
                "comeback_win_rate": round(float(trailing_won.mean()), 4),
                "leader_hold_rate": round(float(1.0 - trailing_won.mean()), 4),
            }
        )

    # 3. Pace & Possession Outcome Backtest by Role (Leading vs Trailing vs Tied) in close games (absMargin <= 8, clock <= 240)
    # Exclude defensive intentional fouls and clock expirations so pace reflects offensive tempo choices
    bt_pool = rec._attach_post_possession_wp(
        df[
            (df["period"] == 4)
            & (df["absMarginStart"] <= 8)
            & (df["startClock"] <= 240)
            & (df["startClock"] >= 10)
            & (~df["outcome"].isin(["Intentional Foul FT", "End of Period"]))
        ].copy()
    )
    role_pace_summary = (
        bt_pool.groupby(["offRole", "paceTier"], as_index=False)
        .agg(
            poss=("offWon", "count"),
            avg_sec=("possSeconds", "mean"),
            ppp=("pointsOff", "mean"),
            tov_rate=("hadTOV", "mean"),
            live_tov_rate=("hadLiveTOV", "mean"),
            three_rate=("had3PA", "mean"),
            rim_rate=("hadRimAtt", "mean"),
            ft_rate=("hadFT", "mean"),
            mean_wp_delta=("wpDeltaOff", "mean"),
            clock_only_wp_delta=("clockOnlyWPDelta", "mean"),
            actual_win_rate=("offWon", "mean"),
            avg_pred_wp_start=("predOffWP", "mean"),
        )
    )
    role_pace_summary["win_rate_minus_expected"] = (
        role_pace_summary["actual_win_rate"] - role_pace_summary["avg_pred_wp_start"]
    )

    # 4. Run 5 canonical coaching scenarios through EndGameRecommender
    scenarios = [
        ("Keep Lead: Up +5 with 2:30 left (Q4)", 150.0, 5, 0),
        ("Keep Lead: Up +3 with 0:32 left (Q4)", 32.0, 3, 1),
        ("Mount Comeback: Down -6 with 2:30 left (Q4)", 150.0, -6, 0),
        ("Mount Comeback: Down -4 with 0:45 left (Q4)", 45.0, -4, 1),
        ("Tied Game: Even 0 with 0:34 left (Q4, 2-for-1 window)", 34.0, 0, 1),
    ]
    scenario_outputs = []
    for label, clk, margin, bonus in scenarios:
        res = rec.evaluate_strategies(start_clock=clk, margin_off=margin, def_in_bonus=bonus, top_k=100)
        scenario_outputs.append(
            {
                "scenario": label,
                "role": res["role"],
                "model_wp": res["model_wp"],
                "similar_n": res["similar_n"],
                "similar_win_rate": res["similar_win_rate"],
                "similar_ci_95": res["similar_ci_95"],
                "winners_profile": res["winners_profile"],
                "losers_profile": res["losers_profile"],
                "top_3_strategies": res["strategy_recommendations"].head(3).to_dict("records"),
                "pace_comparison": res["pace_comparison"].to_dict("records"),
            }
        )

    # 5. Live 2026-27 Case Study: Replay a close Dec 2026 game's last 5:00
    live_games = df[df["dataSource"] == "live_2026_27"]
    case_study = {}
    if not live_games.empty:
        # Pick the tightest game with most Q4 clutch possessions
        counts = live_games[live_games["period"] == 4].groupby("gameId").agg(
            n=("offWon", "count"), min_abs=("absMarginStart", "min")
        )
        best_gid = counts.sort_values(["min_abs", "n"], ascending=[True, False]).index[0]
        g_rows = live_games[(live_games["gameId"] == best_gid) & (live_games["period"] == 4)].copy()
        g_rows = rec._attach_post_possession_wp(g_rows)
        case_study = {
            "gameId": best_gid,
            "matchup": f"{g_rows.iloc[0]['offTricode']} vs {g_rows.iloc[0]['defTricode']}",
            "timeline": g_rows[
                [
                    "startClock",
                    "endClock",
                    "offTricode",
                    "scoreOffStart",
                    "scoreDefStart",
                    "marginOffStart",
                    "possSeconds",
                    "paceTier",
                    "outcome",
                    "pointsOff",
                    "predOffWP",
                    "wpDeltaOff",
                ]
            ].to_dict("records"),
        }

    summary = {
        "subset_metrics": subset_metrics,
        "calibration_deciles": cal_table.to_dict("records"),
        "comeback_rates_from_5m": comeback_rates,
        "role_pace_summary": role_pace_summary.round(4).to_dict("records"),
        "scenarios": scenario_outputs,
        "live_2026_27_case_study": case_study,
    }

    with open(REPORTS_DIR / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    role_pace_summary.round(4).to_csv(REPORTS_DIR / "role_pace_summary.csv", index=False)
    cal_table.to_csv(REPORTS_DIR / "calibration_deciles.csv", index=False)

    print("=== COMPETITIVE SUBSET METRICS ===")
    print(json.dumps(subset_metrics, indent=2))
    print("\n=== COMEBACK RATES FROM 5:00 MARK ===")
    print(pd.DataFrame(comeback_rates).to_string(index=False))
    print("\n=== ROLE x PACE EMPIRICAL PERFORMANCE (Margin <= 8, Clock <= 4:00) ===")
    print(role_pace_summary.round(4).to_string(index=False))
    print("\n=== SCENARIO RECOMMENDATIONS ===")
    for sc in scenario_outputs:
        print(f"\n[{sc['scenario']}] Model WP={sc['model_wp']:.1%}, Similar(n={sc['similar_n']})={sc['similar_win_rate']:.1%} {sc['similar_ci_95']}")
        print(pd.DataFrame(sc["top_3_strategies"])[["strategy", "expectedSec", "expectedPPP", "tovRisk", "expectedWPAfter", "expectedWPDelta", "clockEffectWPDelta"]].to_string(index=False))

    return summary


if __name__ == "__main__":
    run_evaluation()
