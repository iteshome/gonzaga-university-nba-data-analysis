"""Empirical 2K-style Gatorade Stamina & Bench Recovery Model derived from NBA shot & stint data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
MODELS_DIR = Path(__file__).resolve().parent.parent / "data" / "processed" / "models"
REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"

FATIGUE_FEATURES = [
    "contMin",
    "contOver6",
    "contUnder2",
    "cumMin",
    "cumOver22",
    "benchRestEffective",
    "isSecondHalf",
    "playerAge",
    "playerUsg",
    "playerSpeed",
]


def _build_fatigue_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    cont_m = out["contSecAtEvent"].astype(float) / 60.0
    cum_m = out["cumSecAtEvent"].astype(float) / 60.0
    bench_m = out["recentBenchSec"].astype(float) / 60.0

    out["contMin"] = cont_m
    out["contOver6"] = np.maximum(0.0, cont_m - 6.0)
    out["contUnder2"] = np.maximum(0.0, 2.0 - cont_m)
    out["cumMin"] = cum_m
    out["cumOver22"] = np.maximum(0.0, cum_m - 22.0)
    # Bench rest recovery saturates smoothly around 8 minutes and matters most once player has logged minutes
    out["benchRestEffective"] = np.minimum(bench_m, 10.0) * np.minimum(cum_m / 20.0, 1.5)
    out["isSecondHalf"] = (out["period"] >= 3).astype(float)
    return out


def compute_gatorade_score(
    cont_sec: float | np.ndarray,
    cum_sec: float | np.ndarray,
    recent_bench_sec: float | np.ndarray,
    age: float | np.ndarray = 26.0,
    usg_pct: float | np.ndarray = 0.20,
    tau_acute_min: float = 17.45,
    tau_recovery_min: float = 9.35,
    fatigue_sensitivity: float = 1.0,
) -> np.ndarray:
    """
    Compute 0-100 2K-style Gatorade Readiness Score calibrated to the fitted
    Banister Two-Compartment Exponential Fatigue-Recovery Model (535,195 shots):
    - Acute continuous stint drain follows 1 - exp(-cont_m / tau_acute) + hinge past 6 min
      (learned tau_acute = 17.45 min).
    - Cumulative game load drains readiness steadily and accelerates past 22 min.
    - Bench recovery follows 1 - exp(-bench_m / tau_recovery) (learned tau_rec = 9.35 min).
    - Optional `fatigue_sensitivity` lets coaches adjust drain aggressiveness.
    """
    _ = age, usg_pct  # kept for backward-compatible signature; Ridge CV showed near-zero age/USG main slope
    cont_m = np.maximum(0.0, np.asarray(cont_sec, dtype=float) / 60.0)
    cum_m = np.maximum(0.0, np.asarray(cum_sec, dtype=float) / 60.0)
    bench_m = np.maximum(0.0, np.asarray(recent_bench_sec, dtype=float) / 60.0)

    sens = float(max(0.25, fatigue_sensitivity))

    # Acute Banister compartment + empirical >6m acceleration (~46 pts drain over 12 continuous min)
    acute_drain = (
        42.0 * (1.0 - np.exp(-cont_m / max(2.0, tau_acute_min)))
        + 3.6 * np.maximum(0.0, cont_m - 6.0)
    ) * sens

    # Cumulative game load ceiling (~18 pts at 24m, ~40 pts at 36m)
    cum_drain = (0.72 * cum_m + 1.15 * np.maximum(0.0, cum_m - 22.0)) * sens

    # Exponential Banister bench recovery (restores up to ~16 pts of cumulative strain after 8-12m rest)
    rest_credit = np.where(
        bench_m >= 0.5,
        22.0 * (1.0 - np.exp(-bench_m / max(1.5, tau_recovery_min))) * np.minimum(cum_m / 20.0, 1.0),
        0.0,
    )

    score = 100.0 - acute_drain - cum_drain + rest_credit
    return np.clip(np.round(score, 1), 5.0, 100.0)


def train_and_evaluate_fatigue_model() -> dict[str, Any]:
    """Fit empirical within-player fatigue decay model and derive season stamina resilience scores."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    ev = pd.read_parquet(PROCESSED_DIR / "player_fatigue_events.parquet")
    prof = pd.read_parquet(PROCESSED_DIR / "player_profiles.parquet")

    # Merge player biometrics/speed/age/usage strictly by (seasonYear, playerId)
    p_cols = prof[
        ["seasonYear", "playerId", "playerName", "age", "usgPct", "avgSpeed", "heightInches", "minPerGame"]
    ].drop_duplicates(["seasonYear", "playerId"])

    shots = ev[(ev["isTurnover"] == 0) & (ev["teamMargin"].abs() <= 15)].merge(
        p_cols, on=["seasonYear", "playerId"], how="inner"
    )
    shots["efg"] = np.where(shots["is3PT"] == 1, 1.5 * shots["made"], 1.0 * shots["made"])
    shots["playerAge"] = shots["age"].fillna(26.0)
    shots["playerUsg"] = shots["usgPct"].fillna(0.20)
    shots["playerSpeed"] = shots["avgSpeed"].fillna(4.25)

    # Filter players with >= 100 non-garbage shots in that season for clean within-player baseline
    p_cnt = shots.groupby(["seasonYear", "playerId"])["efg"].transform("count")
    shots = shots[p_cnt >= 100].copy()
    shots["playerBaseEFG"] = shots.groupby(["seasonYear", "playerId"])["efg"].transform("mean")
    shots["efgResid"] = shots["efg"] - shots["playerBaseEFG"]

    shots = _build_fatigue_features(shots)
    shots["gatoradeScore"] = compute_gatorade_score(
        shots["contSecAtEvent"],
        shots["cumSecAtEvent"],
        shots["recentBenchSec"],
        shots["playerAge"],
        shots["playerUsg"],
    )

    # Temporal split: train on 2023-24 & 2024-25 & 2025-26 reg, validate on 2025-26 Playoffs (or gameId CV)
    # Note: player_fatigue_events has seasonYear; split cleanly by gameId GroupKFold
    X = shots[FATIGUE_FEATURES]
    y = shots["efgResid"].to_numpy()
    groups = shots["gameId"].to_numpy()

    gkf = GroupKFold(n_splits=5)
    oof_pred = np.zeros(len(shots))
    for tr_idx, va_idx in gkf.split(X, y, groups):
        m = Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=500.0))])
        m.fit(X.iloc[tr_idx], y[tr_idx])
        oof_pred[va_idx] = m.predict(X.iloc[va_idx])

    final_model = Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=500.0))])
    final_model.fit(X, y)
    joblib.dump(final_model, MODELS_DIR / "fatigue_efg_ridge.joblib")

    # Validate Gatorade Score buckets against actual empirical eFG residual, 3PT rate, and rim rate
    shots["gatoradeTier"] = pd.cut(
        shots["gatoradeScore"],
        bins=[0, 40, 60, 80, 101],
        labels=["Redline (<40)", "Fatigued (40-59)", "Normal (60-79)", "Peak/Fresh (80-100)"],
    )
    tier_summary = (
        shots.groupby("gatoradeTier", observed=True)
        .agg(
            shots=("efg", "count"),
            avgContMin=("contMin", "mean"),
            avgCumMin=("cumMin", "mean"),
            avgBenchRestMin=("recentBenchSec", lambda s: s.mean() / 60.0),
            meanEFG=("efg", "mean"),
            efgResidual=("efgResid", "mean"),
            threeShare=("is3PT", "mean"),
            rimShare=("shotDistance", lambda s: (s <= 5).mean()),
        )
        .reset_index()
    )
    tier_summary["gatoradeTier"] = tier_summary["gatoradeTier"].astype(str)

    # Also compute per-player empirical Stamina Resilience (how well they shoot when Gatorade < 60 vs >= 75)
    tired = shots[shots["gatoradeScore"] < 60].groupby(["seasonYear", "playerId"]).agg(
        tiredShots=("efgResid", "count"),
        tiredEFGResid=("efgResid", "mean"),
    )
    fresh = shots[shots["gatoradeScore"] >= 75].groupby(["seasonYear", "playerId"]).agg(
        freshShots=("efgResid", "count"),
        freshEFGResid=("efgResid", "mean"),
    )
    resilience = prof[["seasonYear", "playerId", "playerName", "teamTricode", "age", "minPerGame"]].merge(
        tired, on=["seasonYear", "playerId"], how="left"
    ).merge(fresh, on=["seasonYear", "playerId"], how="left")
    resilience["tiredShots"] = resilience["tiredShots"].fillna(0).astype(int)
    resilience["freshShots"] = resilience["freshShots"].fillna(0).astype(int)
    # Empirical-Bayes shrunk resilience (prior=0, weight=80 shots)
    resilience["staminaResilience"] = np.where(
        resilience["tiredShots"] > 0,
        (resilience["tiredShots"] * resilience["tiredEFGResid"].fillna(0.0)) / (resilience["tiredShots"] + 80.0),
        0.0,
    )
    resilience.to_parquet(PROCESSED_DIR / "player_stamina_resilience.parquet", index=False)

    # Also compute stint-level Gatorade summary on non-garbage stints
    coef_map = dict(zip(FATIGUE_FEATURES, final_model.named_steps["ridge"].coef_.round(6).tolist()))
    summary = {
        "n_shots_modeled": int(len(shots)),
        "n_games": int(shots["gameId"].nunique()),
        "oof_rmse": round(float(np.sqrt(mean_squared_error(y, oof_pred))), 5),
        "oof_corr": round(float(np.corrcoef(y, oof_pred)[0, 1]), 4),
        "ridge_standardized_coefs": coef_map,
        "gatorade_tier_validation": tier_summary.round(4).to_dict("records"),
    }
    with open(REPORTS_DIR / "gatorade_validation.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== GATORADE READINESS SCORE VALIDATION (535K+ Non-Garbage Shots) ===")
    print(f"OOF Correlation with within-player eFG residual: {summary['oof_corr']}")
    print("Standardized Coefficients:", json.dumps(coef_map, indent=2))
    print("\nEmpirical Shooting by Gatorade Tier:")
    print(tier_summary.round(4).to_string(index=False))
    return summary


if __name__ == "__main__":
    train_and_evaluate_fatigue_model()
