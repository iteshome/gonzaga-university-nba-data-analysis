"""Empirical model benchmarking: WP models (LogReg, Spline GAM, Physics-GAM, MLP), Banister fatigue, and Stint WLS."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, log_loss, mean_squared_error, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, SplineTransformer, StandardScaler

from src.fatigue_gatorade import compute_gatorade_score
from src.models import PROCESSED_DIR, WP_FEATURES, _build_spline_gam_pipeline, add_wp_features

REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"


def add_physics_wp_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extend WP features with NBA Brownian-bridge normal CDF & last-possession geometry."""
    out = add_wp_features(df)
    clk = np.maximum(out["startClock"].astype(float), 0.5)
    margin = out["marginOffStart"].astype(float)
    # In NBA ~100 poss/48m -> ~2.08 poss/min -> scoring std dev ~ 1.55 pts/min^0.5 => ~0.20 pts/sec^0.5
    # With possession worth ~+1.13 pts for offense, expected final drift ~ margin + 1.13*(1 - 0.5)
    sigma_t = 0.21 * np.sqrt(clk) + 0.8
    out["brownianCDF"] = norm.cdf((margin + 0.85) / sigma_t)
    out["brownianLogit"] = (margin + 0.85) / sigma_t
    out["isUnder24s"] = (clk <= 24.0).astype(int)
    out["isUnder10s"] = (clk <= 10.0).astype(int)
    out["isTied"] = (margin == 0).astype(int)
    return out


PHYSICS_WP_FEATURES = WP_FEATURES + [
    "brownianCDF",
    "brownianLogit",
    "isUnder24s",
    "isUnder10s",
    "isTied",
]


def _build_physics_spline_gam() -> Pipeline:
    preproc = ColumnTransformer(
        transformers=[
            ("clock_spline", SplineTransformer(n_knots=8, degree=3, knots="quantile", include_bias=False), ["logClock"]),
            ("margin_spline", SplineTransformer(n_knots=11, degree=3, knots="quantile", include_bias=False), ["marginOffStart"]),
            ("cdf_spline", SplineTransformer(n_knots=7, degree=3, knots="quantile", include_bias=False), ["brownianCDF"]),
            (
                "core_interactions",
                Pipeline([("poly", PolynomialFeatures(degree=2, include_bias=False)), ("scale", StandardScaler())]),
                ["logClock", "marginOffStart", "brownianLogit", "marginPerSqrtTime", "isOT", "defInBonus", "isUnder24s"],
            ),
            (
                "context_linear",
                StandardScaler(),
                ["isHomeOff", "isPlayoff", "isUnder10s", "isTied", "offTimeoutsUsed", "defTimeoutsUsed", "preORtgDiff", "offPreSecPerPoss", "defPreSecPerPoss"],
            ),
        ],
        remainder="drop",
    )
    return Pipeline([("preproc", preproc), ("scaler_all", StandardScaler()), ("clf", LogisticRegression(alpha=3.0, max_iter=1000))])


def benchmark_wp_models() -> dict:
    df = pd.read_parquet(PROCESSED_DIR / "clutch_possessions.parquet")
    feat = add_physics_wp_features(df)

    train_mask = ~feat["season"].isin(["2025-26_po", "2026-27_live"])
    po_mask = feat["season"] == "2025-26_po"
    live_mask = feat["season"] == "2026-27_live"

    tr = feat[train_mask].reset_index(drop=True)
    y_tr = tr["offWon"].to_numpy()
    groups = tr["gameId"].to_numpy()
    gkf = GroupKFold(n_splits=5)

    oof = {k: np.zeros(len(tr)) for k in ["logreg", "spline_gam", "physics_gam", "mlp", "ensemble_pgam_mlp"]}

    for tr_i, va_i in gkf.split(tr, y_tr, groups):
        m_lr = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(alpha=1.0, max_iter=500))])
        m_lr.fit(tr.iloc[tr_i][WP_FEATURES], y_tr[tr_i])
        oof["logreg"][va_i] = m_lr.predict_proba(tr.iloc[va_i][WP_FEATURES])[:, 1]

        m_gam = _build_spline_gam_pipeline()
        m_gam.fit(tr.iloc[tr_i][WP_FEATURES], y_tr[tr_i])
        oof["spline_gam"][va_i] = m_gam.predict_proba(tr.iloc[va_i][WP_FEATURES])[:, 1]

        m_pgam = _build_physics_spline_gam()
        m_pgam.fit(tr.iloc[tr_i][PHYSICS_WP_FEATURES], y_tr[tr_i])
        oof["physics_gam"][va_i] = m_pgam.predict_proba(tr.iloc[va_i][PHYSICS_WP_FEATURES])[:, 1]

        m_mlp = Pipeline([
            ("s", StandardScaler()),
            ("c", MLPClassifier(hidden_layer_sizes=(48, 24), alpha=0.5, max_iter=60, early_stopping=True, random_state=42)),
        ])
        m_mlp.fit(tr.iloc[tr_i][PHYSICS_WP_FEATURES], y_tr[tr_i])
        oof["mlp"][va_i] = m_mlp.predict_proba(tr.iloc[va_i][PHYSICS_WP_FEATURES])[:, 1]
        oof["ensemble_pgam_mlp"][va_i] = 0.6 * oof["physics_gam"][va_i] + 0.4 * oof["mlp"][va_i]

    def _metrics(y, p, mask=None):
        if mask is not None:
            y, p = y[mask], p[mask]
        return {
            "log_loss": round(float(log_loss(y, p)), 4),
            "brier": round(float(brier_score_loss(y, p)), 4),
            "roc_auc": round(float(roc_auc_score(y, p)), 4),
        }

    comp_mask_tr = (tr["absMarginStart"] <= 10).to_numpy()
    tight_mask_tr = (tr["absMarginStart"] <= 5).to_numpy()

    res = {}
    for k, p in oof.items():
        res[k] = {
            "cv_all": _metrics(y_tr, p),
            "cv_margin_le10": _metrics(y_tr, p, comp_mask_tr),
            "cv_margin_le5": _metrics(y_tr, p, tight_mask_tr),
        }

    # Fit full train models and evaluate on 2025-26 Playoffs & 2026-27 Live holdouts
    f_gam = _build_spline_gam_pipeline().fit(tr[WP_FEATURES], y_tr)
    f_pgam = _build_physics_spline_gam().fit(tr[PHYSICS_WP_FEATURES], y_tr)
    f_mlp = Pipeline([
        ("s", StandardScaler()),
        ("c", MLPClassifier(hidden_layer_sizes=(48, 24), alpha=0.5, max_iter=60, early_stopping=True, random_state=42)),
    ]).fit(tr[PHYSICS_WP_FEATURES], y_tr)

    for hname, hmask in [("holdout_po_25_26", po_mask), ("holdout_live_26_27", live_mask)]:
        sub = feat[hmask]
        yh = sub["offWon"].to_numpy()
        p_g = f_gam.predict_proba(sub[WP_FEATURES])[:, 1]
        p_pg = f_pgam.predict_proba(sub[PHYSICS_WP_FEATURES])[:, 1]
        p_mlp = f_mlp.predict_proba(sub[PHYSICS_WP_FEATURES])[:, 1]
        p_ens = 0.6 * p_pg + 0.4 * p_mlp
        c10 = (sub["absMarginStart"] <= 10).to_numpy()
        res[f"{hname}_spline_gam_le10"] = _metrics(yh, p_g, c10)
        res[f"{hname}_physics_gam_le10"] = _metrics(yh, p_pg, c10)
        res[f"{hname}_mlp_le10"] = _metrics(yh, p_mlp, c10)
        res[f"{hname}_ensemble_le10"] = _metrics(yh, p_ens, c10)

    return res


def benchmark_fatigue_models() -> dict:
    """Compare current Gatorade heuristic vs Two-Compartment Banister Exponential model on 535K shots."""
    ev = pd.read_parquet(PROCESSED_DIR / "player_fatigue_events.parquet")
    prof = pd.read_parquet(PROCESSED_DIR / "player_profiles.parquet")
    p_cols = prof[["seasonYear", "playerId", "age", "usgPct", "avgSpeed"]].drop_duplicates(["seasonYear", "playerId"])
    shots = ev[(ev["isTurnover"] == 0) & (ev["teamMargin"].abs() <= 15)].merge(p_cols, on=["seasonYear", "playerId"], how="inner")
    shots["efg"] = np.where(shots["is3PT"] == 1, 1.5 * shots["made"], 1.0 * shots["made"])
    p_cnt = shots.groupby(["seasonYear", "playerId"])["efg"].transform("count")
    shots = shots[p_cnt >= 100].copy()
    shots["efgResid"] = shots["efg"] - shots.groupby(["seasonYear", "playerId"])["efg"].transform("mean")

    cont_m = shots["contSecAtEvent"].to_numpy(dtype=float) / 60.0
    cum_m = shots["cumSecAtEvent"].to_numpy(dtype=float) / 60.0
    bench_m = shots["recentBenchSec"].to_numpy(dtype=float) / 60.0
    age = shots["age"].fillna(26.0).to_numpy(dtype=float)
    usg = shots["usgPct"].fillna(0.20).to_numpy(dtype=float)
    y = shots["efgResid"].to_numpy(dtype=float)
    groups = shots["gameId"].to_numpy()

    # Current heuristic score
    gat_heur = compute_gatorade_score(shots["contSecAtEvent"], shots["cumSecAtEvent"], shots["recentBenchSec"], age, usg)

    # Fit Banister 2-compartment model inside GroupKFold:
    # efgResid ~ b0 - b_warm * exp(-cont_m / tau_warm) - b_acute * (1 - exp(-cont_m / tau_acute)) - b_cum * max(0, cum_m - c0) + b_rec * (1 - exp(-bench_m / tau_rec)) * (cum_m / 24)
    gkf = GroupKFold(n_splits=5)
    oof_banister = np.zeros(len(shots))
    oof_heur_lin = np.zeros(len(shots))

    learned_params = []
    for tr_i, va_i in gkf.split(shots, y, groups):
        # Grid/optimize time constants tau_rec, tau_acute on train fold via Ridge over basis
        def _basis(cm, tm, bm, tau_a=7.0, tau_r=5.0, tau_w=1.2):
            return np.column_stack([
                np.exp(-cm / tau_w),                 # cold-start under 2 min
                1.0 - np.exp(-cm / tau_a),           # acute continuous drain
                np.maximum(0.0, cm - 6.0),           # acute hinge past 6m
                tm,                                  # cumulative linear
                np.maximum(0.0, tm - 22.0),          # cumulative hinge past 22m
                (1.0 - np.exp(-bm / tau_r)) * np.minimum(tm / 20.0, 1.5),  # Banister bench recovery
            ])

        def _loss(params):
            tau_a, tau_r = np.clip(params[0], 2.0, 20.0), np.clip(params[1], 1.5, 15.0)
            Xb = _basis(cont_m[tr_i], cum_m[tr_i], bench_m[tr_i], tau_a, tau_r)
            reg = Ridge(alpha=500.0).fit(Xb, y[tr_i])
            return float(mean_squared_error(y[tr_i], reg.predict(Xb)))

        opt = minimize(_loss, x0=[7.0, 5.0], method="Nelder-Mead", options={"maxiter": 25})
        tau_a_hat, tau_r_hat = float(np.clip(opt.x[0], 2.0, 20.0)), float(np.clip(opt.x[1], 1.5, 15.0))
        learned_params.append((tau_a_hat, tau_r_hat))

        X_tr_b = _basis(cont_m[tr_i], cum_m[tr_i], bench_m[tr_i], tau_a_hat, tau_r_hat)
        X_va_b = _basis(cont_m[va_i], cum_m[va_i], bench_m[va_i], tau_a_hat, tau_r_hat)
        reg_b = Ridge(alpha=500.0).fit(X_tr_b, y[tr_i])
        oof_banister[va_i] = reg_b.predict(X_va_b)

        reg_h = Ridge(alpha=500.0).fit(gat_heur[tr_i].reshape(-1, 1), y[tr_i])
        oof_heur_lin[va_i] = reg_h.predict(gat_heur[va_i].reshape(-1, 1))

    return {
        "n_shots": int(len(shots)),
        "heuristic_gatorade_oof_corr": round(float(np.corrcoef(y, oof_heur_lin)[0, 1]), 5),
        "banister_oof_corr": round(float(np.corrcoef(y, oof_banister)[0, 1]), 5),
        "mean_tau_acute_min": round(float(np.mean([p[0] for p in learned_params])), 2),
        "mean_tau_recovery_min": round(float(np.mean([p[1] for p in learned_params])), 2),
    }


def benchmark_stint_wls_weights() -> dict:
    """Fit possession-weighted Ridge Regression on 5v5 stints to empirically calibrate substitution weights."""
    stints = pd.read_parquet(PROCESSED_DIR / "stints.parquet")
    prof = pd.read_parquet(PROCESSED_DIR / "player_profiles.parquet")

    p_map = prof.set_index(["seasonYear", "playerId"])[
        ["shrunkNetRating", "isStar", "heightInches", "avgSpeed", "age", "usgPct"]
    ].to_dict("index")

    hn, an, hst, ast, hh, ah, hsp, asp = [], [], [], [], [], [], [], []
    for sy, hl, al in zip(stints["seasonYear"], stints["homeLineup"], stints["awayLineup"]):
        hpids = [int(x) for x in hl.split("|")]
        apids = [int(x) for x in al.split("|")]
        h_rec = [p_map.get((sy, p)) for p in hpids if (sy, p) in p_map]
        a_rec = [p_map.get((sy, p)) for p in apids if (sy, p) in p_map]
        hn.append(np.mean([r["shrunkNetRating"] for r in h_rec]) if h_rec else 0.0)
        an.append(np.mean([r["shrunkNetRating"] for r in a_rec]) if a_rec else 0.0)
        hst.append(sum(1 for r in h_rec if r["isStar"]))
        ast.append(sum(1 for r in a_rec if r["isStar"]))
        hh.append(np.mean([r["heightInches"] for r in h_rec]) if h_rec else 78.0)
        ah.append(np.mean([r["heightInches"] for r in a_rec]) if a_rec else 78.0)
        hsp.append(np.mean([r["avgSpeed"] for r in h_rec if pd.notna(r["avgSpeed"])]) if h_rec else 4.25)
        asp.append(np.mean([r["avgSpeed"] for r in a_rec if pd.notna(r["avgSpeed"])]) if a_rec else 4.25)

    stints["talentDiff"] = np.array(hn) - np.array(an)
    stints["starDiff"] = np.array(hst) - np.array(ast)
    stints["ownStarVsOppRest"] = ((np.array(hst) >= 1) & (np.array(ast) == 0)).astype(float) - ((np.array(ast) >= 1) & (np.array(hst) == 0)).astype(float)
    stints["gatDiff"] = (
        compute_gatorade_score(stints["homeAvgContSecStart"], stints["homeAvgCumSecStart"], 0.0)
        - compute_gatorade_score(stints["awayAvgContSecStart"], stints["awayAvgCumSecStart"], 0.0)
    )
    h_diff = np.array(hh) - np.array(ah)
    s_diff = np.array(hsp) - np.array(asp)
    stints["lengthNoSpeedLoss"] = np.where((h_diff >= 1.5) & (s_diff >= -0.04), h_diff, np.where((h_diff <= -1.5) & (s_diff <= 0.04), h_diff, 0.0))

    valid = stints[(stints["possessions"] >= 2) & ((stints["homeScoreStart"] - stints["awayScoreStart"]).abs() <= 18)].copy()
    y = (valid["homeNetPts"] * 100.0 / valid["possessions"]).to_numpy()
    w = valid["possessions"].to_numpy(dtype=float)

    cols = ["talentDiff", "starDiff", "ownStarVsOppRest", "gatDiff", "lengthNoSpeedLoss"]
    X = valid[cols].fillna(0.0).to_numpy()
    groups = valid["gameId"].to_numpy()

    gkf = GroupKFold(n_splits=5)
    oof_wls = np.zeros(len(valid))
    for tr_i, va_i in gkf.split(X, y, groups):
        reg = Ridge(alpha=1000.0)
        reg.fit(X[tr_i], y[tr_i], sample_weight=w[tr_i])
        oof_wls[va_i] = reg.predict(X[va_i])

    full_reg = Ridge(alpha=1000.0).fit(X, y, sample_weight=w)
    # Compare weighted R^2 / RMSE vs old heuristic (0.45 * talentDiff + 2.8 * ownStarVsOppRest + 0.05 * gatDiff + 0.45 * lengthNoSpeedLoss)
    heur_pred = 1.0 + 0.45 * valid["talentDiff"] + 2.8 * valid["ownStarVsOppRest"] + 0.05 * valid["gatDiff"] + 0.45 * valid["lengthNoSpeedLoss"]

    return {
        "n_stints": int(len(valid)),
        "total_poss": int(w.sum()),
        "wls_intercept_hca": round(float(full_reg.intercept_), 3),
        "wls_coefs": {c: round(float(v), 4) for c, v in zip(cols, full_reg.coef_)},
        "wls_oof_weighted_rmse": round(float(np.sqrt(np.average((y - oof_wls) ** 2, weights=w))), 3),
        "heuristic_weighted_rmse": round(float(np.sqrt(np.average((y - heur_pred) ** 2, weights=w))), 3),
        "wls_oof_weighted_corr": round(float(np.corrcoef(y, oof_wls)[0, 1]), 4),
    }


if __name__ == "__main__":
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "wp_benchmarks": benchmark_wp_models(),
        "fatigue_benchmarks": benchmark_fatigue_models(),
        "stint_wls_calibration": benchmark_stint_wls_weights(),
    }
    with open(REPORTS_DIR / "model_benchmarks.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
