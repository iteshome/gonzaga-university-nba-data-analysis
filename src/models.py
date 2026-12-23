"""End-game Win Probability, Historical Situation Similarity, and Strategy Recommendation models."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, SplineTransformer, StandardScaler

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
MODELS_DIR = Path(__file__).resolve().parent.parent / "data" / "processed" / "models"

WP_FEATURES = [
    "startClock",
    "logClock",
    "marginOffStart",
    "marginPerSqrtTime",
    "possGapRatio",
    "isOT",
    "isHomeOff",
    "isPlayoff",
    "defInBonus",
    "offTimeoutsUsed",
    "defTimeoutsUsed",
    "preORtgDiff",
    "offPreORtg",
    "defPreORtg",
    "offPreSecPerPoss",
    "defPreSecPerPoss",
]


def add_wp_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create leak-free pre-possession state features for Win Probability & similarity."""
    out = df.copy()
    clk = np.maximum(out["startClock"].astype(float), 0.5)
    margin = out["marginOffStart"].astype(float)
    out["logClock"] = np.log1p(clk)
    out["marginPerSqrtTime"] = margin / np.sqrt(clk)
    # Approximate possessions behind relative to time left (each poss ~ 15s)
    est_poss_each = np.maximum(clk / 30.0, 0.25)
    out["possGapRatio"] = margin / (2.2 * est_poss_each)
    out["isOT"] = out["isOT"].astype(int)
    out["isPlayoff"] = out["isPlayoff"].astype(int)
    out["preORtgDiff"] = out["offPreORtg"] - out["defPreORtg"]
    return out


@dataclass
class EndGameBundle:
    wp_model: Any
    wp_logreg: Any
    poss_df: pd.DataFrame
    game_metrics: dict[str, Any]


def _build_spline_gam_pipeline() -> Pipeline:
    """Build a smooth Spline + Interaction Logistic GAM tailored for end-game Win Probability."""
    preproc = ColumnTransformer(
        transformers=[
            (
                "clock_spline",
                SplineTransformer(n_knots=8, degree=3, knots="quantile", include_bias=False),
                ["logClock"],
            ),
            (
                "margin_spline",
                SplineTransformer(n_knots=11, degree=3, knots="quantile", include_bias=False),
                ["marginOffStart"],
            ),
            (
                "core_interactions",
                Pipeline([
                    ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                    ("scale", StandardScaler()),
                ]),
                ["logClock", "marginOffStart", "marginPerSqrtTime", "possGapRatio", "isOT", "defInBonus"],
            ),
            (
                "context_linear",
                StandardScaler(),
                ["isHomeOff", "isPlayoff", "offTimeoutsUsed", "defTimeoutsUsed", "preORtgDiff", "offPreSecPerPoss", "defPreSecPerPoss"],
            ),
        ],
        remainder="drop",
    )
    return Pipeline([
        ("preproc", preproc),
        ("scaler_all", StandardScaler()),
        ("clf", LogisticRegression(alpha=2.0, max_iter=1000)),
    ])


def train_win_probability_models(df: pd.DataFrame) -> tuple[Any, Any, dict[str, Any]]:
    """Train & cross-validate end-game Win Probability models with GroupKFold by gameId."""
    feat_df = add_wp_features(df)

    # Temporal split:
    # Train/CV: 2023-24 reg+po, 2024-25 reg+po, 2025-26 reg
    # Holdout 1: 2025-26 Playoffs
    # Holdout 2: 2026-27 Live December games
    train_mask = ~feat_df["season"].isin(["2025-26_po", "2026-27_live"])
    po_holdout_mask = feat_df["season"] == "2025-26_po"
    live_holdout_mask = feat_df["season"] == "2026-27_live"

    train_df = feat_df[train_mask].reset_index(drop=True)
    X_train = train_df[WP_FEATURES]
    y_train = train_df["offWon"].to_numpy()
    groups = train_df["gameId"].to_numpy()

    gkf = GroupKFold(n_splits=5)
    oof_lr = np.zeros(len(train_df))
    oof_gam = np.zeros(len(train_df))

    for tr_idx, va_idx in gkf.split(X_train, y_train, groups):
        lr = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(alpha=1.0, max_iter=500)),
        ])
        lr.fit(X_train.iloc[tr_idx], y_train[tr_idx])
        oof_lr[va_idx] = lr.predict_proba(X_train.iloc[va_idx])[:, 1]

        gam = _build_spline_gam_pipeline()
        gam.fit(X_train.iloc[tr_idx], y_train[tr_idx])
        oof_gam[va_idx] = gam.predict_proba(X_train.iloc[va_idx])[:, 1]

    # Fit final models on full train split
    final_lr = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(alpha=1.0, max_iter=500)),
    ])
    final_lr.fit(X_train, y_train)

    final_gam = _build_spline_gam_pipeline()
    final_gam.fit(X_train, y_train)

    def _eval(y_true, probs):
        return {
            "n_poss": int(len(y_true)),
            "log_loss": round(float(log_loss(y_true, probs)), 4),
            "brier": round(float(brier_score_loss(y_true, probs)), 4),
            "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        }

    metrics = {
        "cv_logreg": _eval(y_train, oof_lr),
        "cv_spline_gam": _eval(y_train, oof_gam),
    }

    for label, mask in [("holdout_2025_26_po", po_holdout_mask), ("holdout_2026_27_live", live_holdout_mask)]:
        sub = feat_df[mask]
        if len(sub) > 0:
            p_lr = final_lr.predict_proba(sub[WP_FEATURES])[:, 1]
            p_gam = final_gam.predict_proba(sub[WP_FEATURES])[:, 1]
            metrics[f"{label}_logreg"] = _eval(sub["offWon"], p_lr)
            metrics[f"{label}_spline_gam"] = _eval(sub["offWon"], p_gam)

    return final_gam, final_lr, metrics


class EndGameRecommender:
    """Retrieves statistically similar historical NBA end-game situations and recommends pace/outcome strategies."""

    def __init__(self, poss_df: pd.DataFrame, wp_model: Any, wp_logreg: Any):
        self.df = add_wp_features(poss_df).reset_index(drop=True)
        self.wp_model = wp_model
        self.wp_logreg = wp_logreg
        # Precompute model WP on every possession for fast counterfactual & backtest comparisons
        self.df["predOffWP"] = self.wp_model.predict_proba(self.df[WP_FEATURES])[:, 1]

        # Precompute end-of-game rest-of-clutch stats per game-team from each possession forward
        self._precompute_rest_of_game()

    def _precompute_rest_of_game(self) -> None:
        """Compute rest-of-game team pace and shot/turnover profile from each possession onward."""
        df = self.df
        # Group by (gameId, offTeamId) in reverse order to get cumulative future counts cleanly
        df = df.sort_values(["gameId", "period", "startClock"], ascending=[True, True, False]).reset_index(drop=True)
        g = df.groupby(["gameId", "offTeamId"], sort=False)

        # Cumulative sums from end of game back to current possession (inclusive)
        rev = df.iloc[::-1].copy()
        rg = rev.groupby(["gameId", "offTeamId"], sort=False)
        rev["remPossCount"] = rg.cumcount() + 1
        rev["remPossSecSum"] = rg["possSeconds"].cumsum()
        rev["rem3PASum"] = rg["had3PA"].cumsum()
        rev["rem2PASum"] = rg["had2PA"].cumsum()
        rev["remRimSum"] = rg["hadRimAtt"].cumsum()
        rev["remFTSum"] = rg["hadFT"].cumsum()
        rev["remTOVSum"] = rg["hadTOV"].cumsum()
        rev["remLiveTOVSum"] = rg["hadLiveTOV"].cumsum()
        rev["remOREBSum"] = rg["hadOREB"].cumsum()
        rev["remPtsSum"] = rg["pointsOff"].cumsum()

        back = rev.iloc[::-1]
        n = back["remPossCount"].to_numpy()
        df["remAvgSecPerPoss"] = back["remPossSecSum"].to_numpy() / n
        df["rem3PARate"] = back["rem3PASum"].to_numpy() / n
        df["remRimRate"] = back["remRimSum"].to_numpy() / n
        df["remFTRate"] = back["remFTSum"].to_numpy() / n
        df["remTOVRate"] = back["remTOVSum"].to_numpy() / n
        df["remLiveTOVRate"] = back["remLiveTOVSum"].to_numpy() / n
        df["remOREBRate"] = back["remOREBSum"].to_numpy() / n
        df["remPPP"] = back["remPtsSum"].to_numpy() / n
        self.df = df

    def predict_state_wp(
        self,
        start_clock: float,
        margin_off: int,
        is_ot: int = 0,
        is_home_off: int = 1,
        is_playoff: int = 0,
        def_in_bonus: int = 0,
        off_timeouts_used: int = 4,
        def_timeouts_used: int = 4,
        off_pre_ortg: float = 114.0,
        def_pre_ortg: float = 114.0,
        off_pre_sec: float = 14.2,
        def_pre_sec: float = 14.2,
    ) -> float:
        """Predict Win Probability for the possessing team at the given game state."""
        clk = max(float(start_clock), 0.5)
        est_poss_each = max(clk / 30.0, 0.25)
        row = pd.DataFrame(
            [
                {
                    "startClock": float(start_clock),
                    "logClock": float(np.log1p(clk)),
                    "marginOffStart": float(margin_off),
                    "marginPerSqrtTime": float(margin_off) / np.sqrt(clk),
                    "possGapRatio": float(margin_off) / (2.2 * est_poss_each),
                    "isOT": int(is_ot),
                    "isHomeOff": int(is_home_off),
                    "isPlayoff": int(is_playoff),
                    "defInBonus": int(def_in_bonus),
                    "offTimeoutsUsed": int(off_timeouts_used),
                    "defTimeoutsUsed": int(def_timeouts_used),
                    "preORtgDiff": float(off_pre_ortg - def_pre_ortg),
                    "offPreORtg": float(off_pre_ortg),
                    "defPreORtg": float(def_pre_ortg),
                    "offPreSecPerPoss": float(off_pre_sec),
                    "defPreSecPerPoss": float(def_pre_sec),
                }
            ]
        )
        return float(self.wp_model.predict_proba(row[WP_FEATURES])[:, 1][0])

    def find_similar_situations(
        self,
        start_clock: float,
        margin_off: int,
        is_ot: int = 0,
        is_home_off: int = 1,
        def_in_bonus: int = 0,
        pre_ortg_diff: float = 0.0,
        top_k: int = 80,
        exclude_game_id: str | None = None,
    ) -> pd.DataFrame:
        """Retrieve top_k non-overlapping historical games at statistically similar clock/margin/context."""
        df = self.df
        if exclude_game_id is not None:
            df = df[df["gameId"] != exclude_game_id]

        # Match overtime vs regulation Q4
        pool = df[df["isOT"] == int(is_ot)]
        if len(pool) < top_k:
            pool = df

        # Time-adaptive window so 0:20 doesn't match 1:30
        if start_clock <= 30.0:
            clk_tol = max(5.0, start_clock * 0.30)
            margin_tol = 1
        elif start_clock <= 90.0:
            clk_tol = 18.0
            margin_tol = 1
        elif start_clock <= 180.0:
            clk_tol = 28.0
            margin_tol = 2
        else:
            clk_tol = 35.0
            margin_tol = 2

        sub = pool[
            (pool["startClock"].sub(start_clock).abs() <= clk_tol)
            & (pool["marginOffStart"].sub(margin_off).abs() <= margin_tol)
        ].copy()

        # Adaptive relaxation if niche state (e.g. down 14 with 0:25 left) has sparse exact matches
        if sub["gameId"].nunique() < max(25, top_k // 2):
            sub = pool[
                (pool["startClock"].sub(start_clock).abs() <= clk_tol * 1.8)
                & (pool["marginOffStart"].sub(margin_off).abs() <= margin_tol + 2)
            ].copy()
        if sub["gameId"].nunique() < 20:
            sub = pool[
                (pool["startClock"].sub(start_clock).abs() <= max(45.0, clk_tol * 2.5))
                & (pool["marginOffStart"].sub(margin_off).abs() <= margin_tol + 4)
            ].copy()

        if sub.empty:
            return sub

        # Weighted standardized distance prioritizing margin & log-clock precision
        d_margin = (sub["marginOffStart"] - margin_off) / 1.0
        d_clock = (np.log1p(sub["startClock"]) - np.log1p(start_clock)) / 0.18
        d_bonus = (sub["defInBonus"] - def_in_bonus) * 0.6
        d_home = (sub["isHomeOff"] - is_home_off) * 0.85
        d_str = (sub["preORtgDiff"] - pre_ortg_diff) / 12.0

        sub["simDistance"] = np.sqrt(
            (2.4 * d_margin) ** 2 + (2.0 * d_clock) ** 2 + d_bonus**2 + d_home**2 + d_str**2
        )

        # Deduplicate to 1 closest possession per historical game so no single game dominates
        sub = sub.sort_values("simDistance").drop_duplicates(subset=["gameId"], keep="first")
        return sub.head(top_k).reset_index(drop=True)

    def evaluate_strategies(
        self,
        start_clock: float,
        margin_off: int,
        is_ot: int = 0,
        is_home_off: int = 1,
        is_playoff: int = 0,
        def_in_bonus: int = 0,
        off_timeouts_used: int = 4,
        def_timeouts_used: int = 4,
        off_pre_ortg: float = 114.0,
        def_pre_ortg: float = 114.0,
        off_pre_sec: float = 14.2,
        def_pre_sec: float = 14.2,
        top_k: int = 100,
        exclude_game_id: str | None = None,
        prior_w: float = 50.0,
        three_pt_mult: float = 1.0,
        rim_ft_mult: float = 1.0,
        tov_mult: float = 1.0,
    ) -> dict[str, Any]:
        """Evaluate Keeping a Lead vs Mounting a Comeback using similar situations + expected WP transitions."""
        base_wp = self.predict_state_wp(
            start_clock=start_clock,
            margin_off=margin_off,
            is_ot=is_ot,
            is_home_off=is_home_off,
            is_playoff=is_playoff,
            def_in_bonus=def_in_bonus,
            off_timeouts_used=off_timeouts_used,
            def_timeouts_used=def_timeouts_used,
            off_pre_ortg=off_pre_ortg,
            def_pre_ortg=def_pre_ortg,
            off_pre_sec=off_pre_sec,
            def_pre_sec=def_pre_sec,
        )

        sims = self.find_similar_situations(
            start_clock=start_clock,
            margin_off=margin_off,
            is_ot=is_ot,
            is_home_off=is_home_off,
            def_in_bonus=def_in_bonus,
            pre_ortg_diff=off_pre_ortg - def_pre_ortg,
            top_k=top_k,
            exclude_game_id=exclude_game_id,
        )

        # Also get a broader neighborhood for conditional pace x play-style transition estimates
        broad = self.find_similar_situations(
            start_clock=start_clock,
            margin_off=margin_off,
            is_ot=is_ot,
            is_home_off=is_home_off,
            def_in_bonus=def_in_bonus,
            pre_ortg_diff=off_pre_ortg - def_pre_ortg,
            top_k=350,
            exclude_game_id=exclude_game_id,
        )

        # Compute WP AFTER each historical possession in `broad` (zero outcome hindsight for intent!)
        # Opponent now has ball with margin_opp_after = -(margin_off_start + pointsOff)
        # and clock_after = max(0, endClock)
        broad = self._attach_post_possession_wp(broad)
        sims = self._attach_post_possession_wp(sims)

        # 1. Empirical summary from top_k similar games
        n_sim = len(sims)
        emp_win_rate = float(sims["offWon"].mean()) if n_sim else base_wp
        # Wilson 95% CI
        ci_low, ci_high = _wilson_ci(int(sims["offWon"].sum()), n_sim)

        # Winners vs Losers profile (from that possession through end of game)
        winners = sims[sims["offWon"] == 1]
        losers = sims[sims["offWon"] == 0]

        def _profile(frame: pd.DataFrame) -> dict[str, float]:
            if frame.empty:
                return {}
            return {
                "n": int(len(frame)),
                "avg_poss_sec_curr": round(float(frame["possSeconds"].mean()), 2),
                "avg_rem_sec_per_poss": round(float(frame["remAvgSecPerPoss"].mean()), 2),
                "rem_3pa_rate": round(float(frame["rem3PARate"].mean()), 3),
                "rem_rim_rate": round(float(frame["remRimRate"].mean()), 3),
                "rem_ft_rate": round(float(frame["remFTRate"].mean()), 3),
                "rem_tov_rate": round(float(frame["remTOVRate"].mean()), 3),
                "rem_live_tov_rate": round(float(frame["remLiveTOVRate"].mean()), 3),
                "rem_oreb_rate": round(float(frame["remOREBRate"].mean()), 3),
                "rem_ppp": round(float(frame["remPPP"].mean()), 3),
            }

        # 2. Pace-Tier Evaluation on similar situations (exclude defensive intentional fouls & buzzer ends
        #    so pace reflects true offensive tempo choices)
        broad_off_pace = broad[~broad["outcome"].isin(["Intentional Foul FT", "End of Period"])]
        pace_rows = []
        for tier in ["Fast (<8s)", "Normal (8-16s)", "Slow (>16s)"]:
            sub_t = broad_off_pace[broad_off_pace["paceTier"] == tier]
            if len(sub_t) < 6:
                continue
            # Ex-ante expected WP from empirical transition probabilities within this pace tier
            exp_delta_wp = float(sub_t["wpDeltaOff"].mean())
            pace_rows.append(
                {
                    "paceTier": tier,
                    "sampleN": int(len(sub_t)),
                    "avgPossSec": round(float(sub_t["possSeconds"].mean()), 2),
                    "avgPointsOff": round(float(sub_t["pointsOff"].mean()), 3),
                    "tovRate": round(float(sub_t["hadTOV"].mean()), 3),
                    "liveTovRate": round(float(sub_t["hadLiveTOV"].mean()), 3),
                    "threePtRate": round(float(sub_t["had3PA"].mean()), 3),
                    "rimRate": round(float(sub_t["hadRimAtt"].mean()), 3),
                    "ftRate": round(float(sub_t["hadFT"].mean()), 3),
                    "empiricalWinRate": round(float(sub_t["offWon"].mean()), 4),
                    "expectedWPDelta": round(exp_delta_wp, 4),
                    "clockOnlyWPDelta": round(float(sub_t["clockOnlyWPDelta"].mean()), 4),
                }
            )
        pace_df = pd.DataFrame(pace_rows)

        # 3. Ex-ante Strategy Playbook Simulation (Pace x Shot/Possession Intent)
        # Uses empirical NBA clutch transition distributions (make/miss/OREB/TOV/FT) for each strategy
        # conditioned on pace & role, evaluated through our calibrated WP model!
        strategy_df = self._simulate_playbook(
            broad=broad,
            start_clock=start_clock,
            margin_off=margin_off,
            base_wp=base_wp,
            is_ot=is_ot,
            is_home_off=is_home_off,
            is_playoff=is_playoff,
            def_in_bonus=def_in_bonus,
            off_timeouts_used=off_timeouts_used,
            def_timeouts_used=def_timeouts_used,
            off_pre_ortg=off_pre_ortg,
            def_pre_ortg=def_pre_ortg,
            off_pre_sec=off_pre_sec,
            def_pre_sec=def_pre_sec,
            prior_w=prior_w,
            three_pt_mult=three_pt_mult,
            rim_ft_mult=rim_ft_mult,
            tov_mult=tov_mult,
        )

        # 4. Possession outcome breakdown in similar situations
        outcome_df = (
            broad.groupby("outcome", as_index=False)
            .agg(
                count=("outcome", "count"),
                avgPossSec=("possSeconds", "mean"),
                avgPoints=("pointsOff", "mean"),
                winRate=("offWon", "mean"),
                wpDelta=("wpDeltaOff", "mean"),
            )
            .sort_values("count", ascending=False)
        )
        outcome_df["share"] = outcome_df["count"] / max(1, len(broad))

        role = "Leading" if margin_off > 0 else ("Trailing" if margin_off < 0 else "Tied")
        top_strat = strategy_df.iloc[0].to_dict() if not strategy_df.empty else {}

        return {
            "role": role,
            "start_clock": start_clock,
            "margin_off": margin_off,
            "model_wp": round(base_wp, 4),
            "similar_n": n_sim,
            "similar_win_rate": round(emp_win_rate, 4),
            "similar_ci_95": (round(ci_low, 4), round(ci_high, 4)),
            "winners_profile": _profile(winners),
            "losers_profile": _profile(losers),
            "pace_comparison": pace_df,
            "strategy_recommendations": strategy_df,
            "top_recommendation": top_strat,
            "outcome_breakdown": outcome_df,
            "similar_games": sims[
                [
                    "gameId",
                    "season",
                    "offTricode",
                    "defTricode",
                    "startClock",
                    "marginOffStart",
                    "possSeconds",
                    "paceTier",
                    "outcome",
                    "pointsOff",
                    "remAvgSecPerPoss",
                    "rem3PARate",
                    "remTOVRate",
                    "offWon",
                    "simDistance",
                ]
            ].head(20),
        }

    def _attach_post_possession_wp(self, sub: pd.DataFrame) -> pd.DataFrame:
        """Compute offense WP after each historical possession (and clock-only WP delta)."""
        if sub.empty:
            return sub
        sub = sub.copy()
        # After possession: opponent gets ball with margin = -(marginOffStart + pointsOff)
        clk_after = np.maximum(sub["endClock"].astype(float), 0.5)
        opp_margin_after = -(sub["marginOffStart"].astype(float) + sub["pointsOff"].astype(float))
        est_poss_each = np.maximum(clk_after / 30.0, 0.25)

        post_rows = pd.DataFrame(
            {
                "startClock": clk_after,
                "logClock": np.log1p(clk_after),
                "marginOffStart": opp_margin_after,
                "marginPerSqrtTime": opp_margin_after / np.sqrt(clk_after),
                "possGapRatio": opp_margin_after / (2.2 * est_poss_each),
                "isOT": sub["isOT"].astype(int),
                "isHomeOff": 1 - sub["isHomeOff"].astype(int),
                "isPlayoff": sub["isPlayoff"].astype(int),
                "defInBonus": 0,  # simplified next-poss bonus neutral if unknown for opp
                "offTimeoutsUsed": sub["defTimeoutsUsed"].astype(int),
                "defTimeoutsUsed": sub["offTimeoutsUsed"].astype(int),
                "preORtgDiff": sub["defPreORtg"] - sub["offPreORtg"],
                "offPreORtg": sub["defPreORtg"],
                "defPreORtg": sub["offPreORtg"],
                "offPreSecPerPoss": sub["defPreSecPerPoss"],
                "defPreSecPerPoss": sub["offPreSecPerPoss"],
            }
        )
        opp_wp_after = self.wp_model.predict_proba(post_rows[WP_FEATURES])[:, 1]
        # Handle exact 0.0s remaining end-of-game deterministic outcomes & buzzer ties (OT ~57% home / ~43% away)
        end_margin = sub["marginOffStart"] + sub["pointsOff"]
        at_buzzer = sub["endClock"] <= 0.1
        buzzer_tie_wp = np.where(sub["isHomeOff"] == 1, 0.57, 0.43)
        buzzer_wp = np.where(end_margin > 0, 1.0, np.where(end_margin < 0, 0.0, buzzer_tie_wp))
        off_wp_after = np.where(at_buzzer, buzzer_wp, 1.0 - opp_wp_after)
        sub["wpAfterOff"] = off_wp_after
        sub["wpDeltaOff"] = off_wp_after - sub["predOffWP"]

        # Clock-only WP delta (if points scored == 0, how much did burning possSeconds shift WP?)
        zero_margin_opp = -(sub["marginOffStart"].astype(float))
        post_clock_only = post_rows.copy()
        post_clock_only["marginOffStart"] = zero_margin_opp
        post_clock_only["marginPerSqrtTime"] = zero_margin_opp / np.sqrt(clk_after)
        post_clock_only["possGapRatio"] = zero_margin_opp / (2.2 * est_poss_each)
        opp_wp_clk_only = self.wp_model.predict_proba(post_clock_only[WP_FEATURES])[:, 1]
        buzzer_clk_wp = np.where(sub["marginOffStart"] > 0, 1.0, np.where(sub["marginOffStart"] < 0, 0.0, buzzer_tie_wp))
        wp_clk_only = np.where(at_buzzer, buzzer_clk_wp, 1.0 - opp_wp_clk_only)
        sub["clockOnlyWPDelta"] = wp_clk_only - sub["predOffWP"]
        return sub

    def _simulate_playbook(
        self,
        broad: pd.DataFrame,
        start_clock: float,
        margin_off: int,
        base_wp: float,
        is_ot: int,
        is_home_off: int,
        is_playoff: int,
        def_in_bonus: int,
        off_timeouts_used: int,
        def_timeouts_used: int,
        off_pre_ortg: float,
        def_pre_ortg: float,
        off_pre_sec: float,
        def_pre_sec: float,
        prior_w: float = 50.0,
        three_pt_mult: float = 1.0,
        rim_ft_mult: float = 1.0,
        tov_mult: float = 1.0,
    ) -> pd.DataFrame:
        """Evaluate ex-ante Pace x Shot/Possession strategies using empirical outcome rates & WP transitions."""
        # Define actionable tactical profiles observable in PBP
        # Exclude defensive intentional fouls and end-of-period clock expirations from offensive strategy pool
        broad_clean = broad[~broad["outcome"].isin(["Intentional Foul FT", "End of Period"])]
        role = "Leading" if margin_off > 0 else ("Trailing" if margin_off < 0 else "Tied")
        role_pool = self.df[
            (self.df["offRole"] == role)
            & (~self.df["outcome"].isin(["Intentional Foul FT", "End of Period"]))
        ]
        if role_pool.empty:
            role_pool = self.df[~self.df["outcome"].isin(["Intentional Foul FT", "End of Period"])]

        strategies = [
            ("Slow Clock-Drain + Rim/Ball-Security", "Slow (>16s)", (broad_clean["paceTier"] == "Slow (>16s)") & (broad_clean["had3PA"] == 0)),
            ("Slow Clock-Drain + Balanced Shot", "Slow (>16s)", broad_clean["paceTier"] == "Slow (>16s)"),
            ("Normal Half-Court + Rim/FT Attack", "Normal (8-16s)", (broad_clean["paceTier"] == "Normal (8-16s)") & ((broad_clean["hadRimAtt"] == 1) | (broad_clean["hadFT"] == 1))),
            ("Normal Half-Court + 3PT Spacing", "Normal (8-16s)", (broad_clean["paceTier"] == "Normal (8-16s)") & (broad_clean["had3PA"] == 1)),
            ("Fast Pace (<8s) + Rim/FT Pressure", "Fast (<8s)", (broad_clean["paceTier"] == "Fast (<8s)") & ((broad_clean["hadRimAtt"] == 1) | (broad_clean["hadFT"] == 1))),
            ("Fast Pace (<8s) + 3PT Hunt", "Fast (<8s)", (broad_clean["paceTier"] == "Fast (<8s)") & (broad_clean["had3PA"] == 1)),
        ]

        results = []
        pts_vals = np.array([0, 1, 2, 3])
        prior_w = float(max(1.0, prior_w))
        ot_tie_wp = 0.57 if is_home_off else 0.43

        for name, pace_lbl, local_shot_mask in strategies:
            # Pace-tier turnover rate (includes ALL turnovers at this pace so shot filters don't hide TOV risk!)
            loc_pace = broad_clean[broad_clean["paceTier"] == pace_lbl]
            pri_pace = role_pool[role_pool["paceTier"] == pace_lbl]
            n_pace_loc = len(loc_pace)
            p_tov_loc = float(loc_pace["hadTOV"].mean()) if n_pace_loc > 0 else float(pri_pace["hadTOV"].mean())
            p_tov_pri = float(pri_pace["hadTOV"].mean())
            tov_rate = float(np.clip(((n_pace_loc * p_tov_loc + prior_w * p_tov_pri) / (n_pace_loc + prior_w)) * tov_mult, 0.01, 0.65))

            # Non-turnover shot/foul outcome distribution for this specific intent
            loc = broad_clean[local_shot_mask & (broad_clean["hadTOV"] == 0)]
            prior_mask = self._mask_for_strategy(role_pool, pace_lbl, name) & (role_pool["hadTOV"] == 0)
            prior = role_pool[prior_mask]

            n_loc = len(loc)
            loc_probs = np.array([(loc["pointsOff"] == p).mean() if n_loc > 0 else 0.0 for p in pts_vals])
            if n_loc > 0:
                loc_probs[3] += (loc["pointsOff"] >= 4).mean()
            pri_probs = np.array([(prior["pointsOff"] == p).mean() for p in pts_vals])
            pri_probs[3] += (prior["pointsOff"] >= 4).mean()

            shot_probs = (n_loc * loc_probs + prior_w * pri_probs) / (n_loc + prior_w)
            # Apply optional user efficiency sensitivity multipliers while keeping probabilities valid
            shot_probs[3] = shot_probs[3] * float(three_pt_mult)
            shot_probs[1] = shot_probs[1] * float(rim_ft_mult)
            shot_probs[2] = shot_probs[2] * float(rim_ft_mult)
            shot_probs[0] = max(0.02, 1.0 - float(shot_probs[1:].sum()))
            shot_probs = np.maximum(shot_probs, 0.0)
            shot_probs = shot_probs / shot_probs.sum()

            # Combine unconditional pace-tier turnover risk + non-turnover scoring distribution
            blended_probs = (1.0 - tov_rate) * shot_probs
            blended_probs[0] += tov_rate
            blended_probs = blended_probs / blended_probs.sum()

            # Expected clock elapsed at this pace tier (including turnovers)
            loc_sec = float(loc_pace["possSeconds"].mean()) if n_pace_loc > 0 else float(pri_pace["possSeconds"].mean())
            pri_sec = float(pri_pace["possSeconds"].mean())
            exp_sec = (n_pace_loc * loc_sec + prior_w * pri_sec) / (n_pace_loc + prior_w)
            exp_sec = min(exp_sec, float(start_clock))

            exp_ppp = float(np.sum(pts_vals * blended_probs))

            # Evaluate expected post-possession WP across pts in {0, 1, 2, 3}
            clk_after = max(0.0, float(start_clock) - exp_sec)
            exp_wp_after = 0.0
            for pts, prob in zip(pts_vals, blended_probs):
                new_margin_off = margin_off + int(pts)
                if clk_after <= 0.1:
                    wp_p = 1.0 if new_margin_off > 0 else (0.0 if new_margin_off < 0 else ot_tie_wp)
                else:
                    opp_wp = self.predict_state_wp(
                        start_clock=max(clk_after, 0.5),
                        margin_off=-new_margin_off,
                        is_ot=is_ot,
                        is_home_off=1 - is_home_off,
                        is_playoff=is_playoff,
                        def_in_bonus=0,
                        off_timeouts_used=def_timeouts_used,
                        def_timeouts_used=off_timeouts_used,
                        off_pre_ortg=def_pre_ortg,
                        def_pre_ortg=off_pre_ortg,
                        off_pre_sec=def_pre_sec,
                        def_pre_sec=off_pre_sec,
                    )
                    wp_p = 1.0 - opp_wp
                exp_wp_after += float(prob) * wp_p

            # Clock-only effect (if 0 pts scored, pure clock burn/save value)
            if clk_after <= 0.1:
                wp_zero = 1.0 if margin_off > 0 else (0.0 if margin_off < 0 else ot_tie_wp)
            else:
                wp_zero = 1.0 - self.predict_state_wp(
                    start_clock=max(clk_after, 0.5),
                    margin_off=-margin_off,
                    is_ot=is_ot,
                    is_home_off=1 - is_home_off,
                    is_playoff=is_playoff,
                    def_in_bonus=0,
                    off_timeouts_used=def_timeouts_used,
                    def_timeouts_used=off_timeouts_used,
                    off_pre_ortg=def_pre_ortg,
                    def_pre_ortg=off_pre_ortg,
                    off_pre_sec=def_pre_sec,
                    def_pre_sec=off_pre_sec,
                )

            results.append(
                {
                    "strategy": name,
                    "paceTier": pace_lbl,
                    "expectedSec": round(exp_sec, 1),
                    "expectedPPP": round(exp_ppp, 3),
                    "tovRisk": round(tov_rate, 3),
                    "localSampleN": int(n_loc),
                    "expectedWPAfter": round(exp_wp_after, 4),
                    "expectedWPDelta": round(exp_wp_after - base_wp, 4),
                    "clockEffectWPDelta": round(wp_zero - base_wp, 4),
                    "p0": round(float(blended_probs[0]), 3),
                    "p1": round(float(blended_probs[1]), 3),
                    "p2": round(float(blended_probs[2]), 3),
                    "p3": round(float(blended_probs[3]), 3),
                }
            )

        res_df = pd.DataFrame(results).sort_values("expectedWPAfter", ascending=False).reset_index(drop=True)
        return res_df

    @staticmethod
    def _mask_for_strategy(df: pd.DataFrame, pace_lbl: str, name: str) -> pd.Series:
        m = df["paceTier"] == pace_lbl
        if "Rim/Ball-Security" in name:
            return m & (df["had3PA"] == 0)
        if "Rim/FT" in name:
            return m & ((df["hadRimAtt"] == 1) | (df["hadFT"] == 1))
        if "3PT" in name:
            return m & (df["had3PA"] == 1)
        return m


def _wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1.0 + z**2 / n
    center = (p + z**2 / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z**2 / (4.0 * n)) / n)) / denom
    return (float(max(0.0, center - half)), float(min(1.0, center + half)))


def train_and_save_bundle() -> EndGameBundle:
    """Load processed clutch possessions, train models, save bundle & validation metrics."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    poss_df = pd.read_parquet(PROCESSED_DIR / "clutch_possessions.parquet")
    wp_gam, wp_lr, metrics = train_win_probability_models(poss_df)

    bundle = EndGameBundle(wp_model=wp_gam, wp_logreg=wp_lr, poss_df=poss_df, game_metrics=metrics)
    joblib.dump(wp_gam, MODELS_DIR / "wp_spline_gam.joblib")
    joblib.dump(wp_lr, MODELS_DIR / "wp_logreg.joblib")
    with open(MODELS_DIR / "wp_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("WP Validation Metrics:")
    print(json.dumps(metrics, indent=2))
    return bundle


if __name__ == "__main__":
    train_and_save_bundle()
