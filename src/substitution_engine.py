"""Opponent-vulnerability, Hydration Sponsor freshness, and physical-matchup substitution engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.fatigue_gatorade import compute_gatorade_score
from src.lineup_guardrails import (
    evaluate_lineup_guardrails,
    is_perimeter_shooter,
    is_rim_protector,
)
from src.player_profiles import PROCESSED_DIR, STYLE_COLS


def _cosine_sim_matrix(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between rows of A and vector b."""
    b_norm = np.linalg.norm(b)
    if b_norm == 0:
        return np.zeros(len(A))
    a_norms = np.linalg.norm(A, axis=1)
    denom = np.maximum(a_norms * b_norm, 1e-8)
    return (A @ b) / denom


def format_height(inches: float | int | None) -> str:
    if inches is None or pd.isna(inches):
        return "N/A"
    inches_i = int(round(float(inches)))
    return f"{inches_i // 12}'{inches_i % 12}\""


@dataclass
class SubstitutionWeights:
    """User-adjustable substitution scoring weights (defaults calibrated via 96,868-stint WLS & 535K-shot FE)."""

    talent_weight: float = 0.77           # WLS beta=0.7662 on shrunk lineup NetRtg diff
    star_attack_weight: float = 1.47      # WLS starDiff(0.8356) + ownStarVsOppRest(0.6365)
    fatigue_weight: float = 1.00          # Shot FE multiplier (Redline <40 = -2.48% eFG)
    matchup_length_weight: float = 0.26   # WLS beta=0.2581 per inch height/length without speed loss
    foul_protect_weight: float = 2.60     # Foul-trouble protection / risk penalty
    same_pos_weight: float = 0.50         # Archetype continuity guard
    gatorade_sensitivity: float = 1.00    # Banister stamina drain multiplier
    rim_guardrail_penalty: float = 2.50   # Penalty when swap leaves 0 rim protectors
    spacing_guardrail_penalty: float = 1.25  # Penalty per shooter below 3 perimeter shooters


class SubstitutionAdvisor:
    """Recommends tactical NBA substitutions from opponent lineup quality, Gatorade stamina, and physical mismatches."""

    def __init__(self, profiles_df: pd.DataFrame, resilience_df: pd.DataFrame | None = None):
        self.profiles = profiles_df.copy()
        if resilience_df is not None and not resilience_df.empty:
            res_sub = resilience_df[["seasonYear", "playerId", "staminaResilience", "tiredShots"]].drop_duplicates(
                ["seasonYear", "playerId"]
            )
            self.profiles = self.profiles.merge(res_sub, on=["seasonYear", "playerId"], how="left")
        else:
            self.profiles["staminaResilience"] = 0.0
            self.profiles["tiredShots"] = 0

        self.profiles["staminaResilience"] = self.profiles["staminaResilience"].fillna(0.0)
        self.z_cols = [f"z_{c}" for c in STYLE_COLS]

    def get_team_roster(self, season_year: str, team_tricode: str, rotation_only: bool = True) -> pd.DataFrame:
        sub = self.profiles[
            (self.profiles["seasonYear"] == season_year) & (self.profiles["teamTricode"] == team_tricode)
        ].copy()
        if rotation_only and sub["isRotation"].sum() >= 7:
            sub = sub[sub["isRotation"] | (sub["minPerGame"] >= 6.0)]
        return sub.sort_values(["minPerGame", "pie"], ascending=False).reset_index(drop=True)

    def find_physical_mismatch_targets(
        self,
        season_year: str,
        own_team: str,
        opp_team: str,
        min_style_sim: float = 0.55,
        min_height_adv: float = 1.5,
        max_speed_loss: float = 0.06,
    ) -> pd.DataFrame:
        """
        Scan own_team vs opp_team rosters for same-type physical upgrades:
        own player shares playing style with opp player, is taller OR has longer wingspan, and is NOT slower.
        """
        own = self.get_team_roster(season_year, own_team, rotation_only=True)
        opp = self.get_team_roster(season_year, opp_team, rotation_only=True)
        if own.empty or opp.empty:
            return pd.DataFrame()

        Z_own = own[self.z_cols].fillna(0.0).to_numpy()
        rows = []
        for _, op in opp.iterrows():
            z_op = op[self.z_cols].fillna(0.0).to_numpy(dtype=float)
            sims = _cosine_sim_matrix(Z_own, z_op)

            for idx, ow in own.iterrows():
                sim = float(sims[idx])
                same_arch = ow["archetype"] == op["archetype"]
                # Require genuine style alignment (never match dissimilar players just via broad cluster edge)
                if sim < 0.48 or (sim < min_style_sim and not same_arch):
                    continue

                h_diff = float(ow["heightInches"] - op["heightInches"])
                w_diff = (
                    float(ow["wingspanInches"] - op["wingspanInches"])
                    if pd.notna(ow["wingspanInches"]) and pd.notna(op["wingspanInches"])
                    else np.nan
                )
                spd_own = float(ow["avgSpeed"]) if pd.notna(ow["avgSpeed"]) else np.nan
                spd_op = float(op["avgSpeed"]) if pd.notna(op["avgSpeed"]) else np.nan
                spd_diff = (spd_own - spd_op) if (not np.isnan(spd_own) and not np.isnan(spd_op)) else 0.0

                # Not slower condition
                if spd_diff < -max_speed_loss:
                    continue

                # Taller OR significantly longer wingspan
                is_taller = h_diff >= min_height_adv
                is_longer = (not np.isnan(w_diff)) and (w_diff >= 2.0)
                if not (is_taller or is_longer):
                    continue

                # Composite physical upgrade score
                length_gain = max(0.0, h_diff) + (0.75 * max(0.0, w_diff) if not np.isnan(w_diff) else 0.0)
                net_gap = float(ow["netRating"] - op["netRating"])
                score = length_gain * (0.6 + 0.4 * max(sim, 0.5)) + max(0.0, spd_diff) * 4.0 + 0.12 * net_gap

                rows.append(
                    {
                        "ownPlayerId": int(ow["playerId"]),
                        "ownPlayer": ow["playerName"],
                        "ownArchetype": ow["archetype"],
                        "ownHeight": format_height(ow["heightInches"]),
                        "ownHeightIn": float(ow["heightInches"]),
                        "ownWingspanIn": round(float(ow["wingspanInches"]), 2) if pd.notna(ow["wingspanInches"]) else np.nan,
                        "ownSpeed": round(spd_own, 2) if not np.isnan(spd_own) else np.nan,
                        "ownNetRating": round(float(ow["netRating"]), 1),
                        "oppPlayerId": int(op["playerId"]),
                        "oppPlayer": op["playerName"],
                        "oppArchetype": op["archetype"],
                        "oppHeight": format_height(op["heightInches"]),
                        "oppHeightIn": float(op["heightInches"]),
                        "oppWingspanIn": round(float(op["wingspanInches"]), 2) if pd.notna(op["wingspanInches"]) else np.nan,
                        "oppSpeed": round(spd_op, 2) if not np.isnan(spd_op) else np.nan,
                        "oppNetRating": round(float(op["netRating"]), 1),
                        "styleSimilarity": round(sim, 3),
                        "sameArchetype": bool(same_arch),
                        "heightAdvIn": round(h_diff, 1),
                        "wingspanAdvIn": round(w_diff, 2) if not np.isnan(w_diff) else np.nan,
                        "speedDiffMph": round(spd_diff, 2),
                        "mismatchScore": round(score, 2),
                    }
                )

        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(rows).sort_values("mismatchScore", ascending=False).reset_index(drop=True)

    def recommend_substitutions(
        self,
        season_year: str,
        own_team: str,
        opp_team: str,
        own_on_ids: list[int],
        opp_on_ids: list[int],
        player_fatigue_state: dict[int, dict[str, float]] | None = None,
        recent_opp_sub_in_id: int | None = None,
        game_period: int = 2,
        clock_sec: float = 360.0,
        score_margin: int = 0,
        active_own_ids: list[int] | None = None,
        active_opp_ids: list[int] | None = None,
        fouls_map: dict[int, int] | None = None,
        weights: SubstitutionWeights | None = None,
    ) -> dict[str, Any]:
        """
        Evaluate live opponent lineup vulnerability + Gatorade fatigue + physical/style matchups
        to rank the best bench substitutions for own_team at ANY point in the game.
        Supports live game-day active roster filtering, foul-trouble awareness, and adjustable weights.
        """
        w = weights or SubstitutionWeights()
        roster_own = self.get_team_roster(season_year, own_team, rotation_only=False)
        roster_opp = self.get_team_roster(season_year, opp_team, rotation_only=False)
        if active_own_ids is not None:
            roster_own = roster_own[roster_own["playerId"].isin(set(active_own_ids) | set(own_on_ids))].copy()
        if active_opp_ids is not None:
            roster_opp = roster_opp[roster_opp["playerId"].isin(set(active_opp_ids) | set(opp_on_ids))].copy()
        fatigue_map = player_fatigue_state or {}
        foul_lookup = fouls_map or {}

        def _enrich_unit(roster_df: pd.DataFrame, ids: list[int]) -> pd.DataFrame:
            sub = roster_df[roster_df["playerId"].isin(ids)].copy()
            g_scores, cont_m, cum_m, bench_m = [], [], [], []
            for _, r in sub.iterrows():
                pid = int(r["playerId"])
                st = fatigue_map.get(pid, {})
                c_sec = float(st.get("contSec", 240.0))
                t_sec = float(st.get("cumSec", 600.0))
                b_sec = float(st.get("recentBenchSec", 0.0))
                g = float(
                    compute_gatorade_score(
                        c_sec,
                        t_sec,
                        b_sec,
                        age=float(r.get("age", 26.0) or 26.0),
                        usg_pct=float(r.get("usgPct", 0.20) or 0.20),
                        fatigue_sensitivity=w.gatorade_sensitivity,
                    )
                )
                g_scores.append(g)
                cont_m.append(round(c_sec / 60.0, 1))
                cum_m.append(round(t_sec / 60.0, 1))
                bench_m.append(round(b_sec / 60.0, 1))
            sub["gatoradeScore"] = g_scores
            sub["contMin"] = cont_m
            sub["cumMin"] = cum_m
            sub["recentBenchMin"] = bench_m
            sub["fouls"] = [int(foul_lookup.get(int(pid), 0)) for pid in sub["playerId"]]
            return sub

        own_on = _enrich_unit(roster_own, own_on_ids)
        opp_on = _enrich_unit(roster_opp, opp_on_ids)
        if active_own_ids is not None:
            own_bench_ids = [
                int(pid)
                for pid in roster_own["playerId"].tolist()
                if int(pid) not in set(own_on_ids)
            ]
        else:
            own_bench_ids = [
                int(pid)
                for pid in roster_own["playerId"].tolist()
                if int(pid) not in set(own_on_ids) and bool(roster_own.loc[roster_own["playerId"] == pid, "isRotation"].iloc[0])
            ]
        # Default rested state for bench players if not provided
        own_bench = _enrich_unit(
            roster_own.assign(_def=1),
            own_bench_ids,
        )
        # Ensure bench players without explicit fatigue state default to rested (contSec=0, benchSec=360)
        for idx, r in own_bench.iterrows():
            pid = int(r["playerId"])
            if pid not in fatigue_map:
                g = float(
                    compute_gatorade_score(
                        0.0,
                        600.0,
                        360.0,
                        age=float(r.get("age", 26.0) or 26.0),
                        usg_pct=float(r.get("usgPct", 0.20) or 0.20),
                        fatigue_sensitivity=w.gatorade_sensitivity,
                    )
                )
                own_bench.at[idx, "gatoradeScore"] = g
                own_bench.at[idx, "contMin"] = 0.0
                own_bench.at[idx, "recentBenchMin"] = 6.0

        # Assess Opponent Vulnerability
        opp_stars_on = int(opp_on["isStar"].sum())
        own_stars_on = int(own_on["isStar"].sum())
        opp_avg_net = float(opp_on["netRating"].mean()) if not opp_on.empty else 0.0
        own_avg_net = float(own_on["netRating"].mean()) if not own_on.empty else 0.0
        opp_avg_gat = float(opp_on["gatoradeScore"].mean()) if not opp_on.empty else 80.0
        opp_min_gat = float(opp_on["gatoradeScore"].min()) if not opp_on.empty else 80.0
        own_avg_gat = float(own_on["gatoradeScore"].mean()) if not own_on.empty else 80.0
        own_rim_on = sum(1 for _, r in own_on.iterrows() if is_rim_protector(r))
        own_shooters_on = sum(1 for _, r in own_on.iterrows() if is_perimeter_shooter(r))
        opp_rim_on = sum(1 for _, r in opp_on.iterrows() if is_rim_protector(r))
        opp_shooters_on = sum(1 for _, r in opp_on.iterrows() if is_perimeter_shooter(r))

        opp_stars_off = roster_opp[(~roster_opp["playerId"].isin(opp_on_ids)) & (roster_opp["isStar"])]["playerName"].tolist()
        is_star_resting_window = (opp_stars_on == 0) or (len(opp_stars_off) >= 1 and opp_avg_net < 1.5)

        # Evaluate every feasible (bench_in -> on_court_out) swap
        swap_rows = []
        Z_opp = opp_on[self.z_cols].fillna(0.0).to_numpy()

        for _, bin_p in own_bench.iterrows():
            z_in = bin_p[self.z_cols].fillna(0.0).to_numpy(dtype=float)
            sims_to_opp = _cosine_sim_matrix(Z_opp, z_in) if len(opp_on) > 0 else np.array([])

            # Check best physical/archetype target among opponent players on court (prioritizing recent sub if given)
            best_target_note = ""
            best_matchup_bonus = 0.0
            best_target_name = ""
            for o_idx, (_, op) in enumerate(opp_on.iterrows()):
                sim = float(sims_to_opp[o_idx]) if len(sims_to_opp) else 0.0
                same_type = (sim >= 0.55) or (bin_p["archetype"] == op["archetype"] and sim >= 0.45)
                if not same_type:
                    continue
                h_adv = float(bin_p["heightInches"] - op["heightInches"])
                w_adv = (
                    float(bin_p["wingspanInches"] - op["wingspanInches"])
                    if pd.notna(bin_p["wingspanInches"]) and pd.notna(op["wingspanInches"])
                    else np.nan
                )
                spd_in = float(bin_p["avgSpeed"]) if pd.notna(bin_p["avgSpeed"]) else np.nan
                spd_op = float(op["avgSpeed"]) if pd.notna(op["avgSpeed"]) else np.nan
                spd_diff = (spd_in - spd_op) if (not np.isnan(spd_in) and not np.isnan(spd_op)) else 0.0

                is_recent_sub = (recent_opp_sub_in_id is not None) and (int(op["playerId"]) == int(recent_opp_sub_in_id))
                if spd_diff >= -0.06 and (h_adv >= 1.5 or (not np.isnan(w_adv) and w_adv >= 2.0)):
                    eff_len = max(0.0, h_adv) + (0.50 * max(0.0, w_adv) if not np.isnan(w_adv) else 0.0)
                    if is_recent_sub:
                        eff_len *= 1.30
                    if eff_len > best_matchup_bonus:
                        best_matchup_bonus = eff_len
                        best_target_name = op["playerName"]
                        w_txt = f", {w_adv:+.1f}\" wingspan" if not np.isnan(w_adv) else ""
                        tag = " [Opp New Sub]" if is_recent_sub else ""
                        best_target_note = (
                            f"Exploits {op['playerName']}{tag} (sim={sim:.2f}): "
                            f"{h_adv:+.1f}\" height{w_txt}, {spd_diff:+.2f} mph speed"
                        )

            # Compare swapping bin_p for each current on-court player `bout_p`
            for _, bout_p in own_on.iterrows():
                # 1. Talent / Star-Resting Fit (using sample-size-shrunk Net Rating swing per 100 poss)
                own_net_in = float(bin_p.get("shrunkNetRating", bin_p["netRating"]))
                own_net_out = float(bout_p.get("shrunkNetRating", bout_p["netRating"]))
                talent_diff = own_net_in - own_net_out
                star_attack_bonus = 0.0
                if is_star_resting_window:
                    if bool(bin_p["isStar"]) and not bool(bout_p["isStar"]):
                        star_attack_bonus += w.star_attack_weight
                    elif float(bin_p["usgPct"] - bout_p["usgPct"]) >= 0.04:
                        star_attack_bonus += w.star_attack_weight * 0.55

                # 2. 2K Gatorade Freshness Swing (calibrated to -2.48% eFG / ~3.2 lineup NetPts at Redline <40)
                gat_diff = float(bin_p["gatoradeScore"] - bout_p["gatoradeScore"])
                fatigue_relief_net = 0.0
                if bout_p["gatoradeScore"] < 40:
                    fatigue_relief_net += 3.2
                elif bout_p["gatoradeScore"] < 60:
                    fatigue_relief_net += 1.5
                elif bout_p["gatoradeScore"] < 70 and gat_diff >= 15:
                    fatigue_relief_net += 0.7
                # Add shrunk empirical stamina resilience tie-breaker
                fatigue_relief_net += float(bin_p["staminaResilience"] - bout_p["staminaResilience"]) * 35.0

                opp_fatigue_exploit = 0.0
                if opp_min_gat < 58 and float(bin_p["gatoradeScore"]) >= 80 and float(bin_p["avgSpeed"] or 4.2) >= 4.25:
                    opp_fatigue_exploit += 1.0

                fatigue_total = w.fatigue_weight * (fatigue_relief_net + opp_fatigue_exploit)

                # 3. Lineup balance, physical mismatch, & foul-trouble awareness
                same_pos_bonus = w.same_pos_weight if bin_p["archetype"] == bout_p["archetype"] else 0.0
                matchup_pts = w.matchup_length_weight * best_matchup_bonus
                foul_in = int(bin_p.get("fouls", 0))
                foul_out = int(bout_p.get("fouls", 0))
                foul_limit = 3 if game_period <= 2 else (4 if game_period == 3 else 5)
                foul_adj = 0.0
                if foul_out >= foul_limit:
                    foul_adj += w.foul_protect_weight
                if foul_in >= foul_limit:
                    foul_adj -= w.foul_protect_weight * 1.25

                # 4. Lineup balance guardrails on resulting 5-man unit [out -> in]
                out_id = int(bout_p["playerId"])
                after_df = pd.concat(
                    [own_on[own_on["playerId"] != out_id], pd.DataFrame([bin_p])],
                    ignore_index=True,
                )
                guard = evaluate_lineup_guardrails(
                    after_df,
                    rim_penalty=w.rim_guardrail_penalty,
                    spacing_penalty_per_shortfall=w.spacing_guardrail_penalty,
                )

                # Total estimated Net Rating Swing per 100 poss (after guardrail penalties)
                raw_net_swing = (
                    w.talent_weight * talent_diff
                    + star_attack_bonus
                    + fatigue_total
                    + matchup_pts
                    + same_pos_bonus
                    + foul_adj
                )
                est_net_swing = raw_net_swing - guard["guardrailPenalty"]

                reasons = []
                if foul_out >= foul_limit:
                    reasons.append(f"Protect {bout_p['playerName']} ({foul_out} PF)")
                if foul_in >= foul_limit:
                    reasons.append(f"⚠️ {bin_p['playerName']} foul trouble ({foul_in} PF)")
                if bout_p["gatoradeScore"] < 60:
                    reasons.append(f"{bout_p['playerName']} fatigued (Hydration Sponsor {bout_p['gatoradeScore']:.0f})")
                if gat_diff >= 15:
                    reasons.append(f"{gat_diff:+.0f} Hydration Sponsor boost")
                if is_star_resting_window and bool(bin_p["isStar"]) and not bool(bout_p["isStar"]):
                    reasons.append("Punishes opp star-resting unit")
                if best_target_note:
                    reasons.append(best_target_note)
                if talent_diff >= 2.5:
                    reasons.append(f"{talent_diff:+.1f} season NetRtg")
                if guard["guardrailNote"]:
                    reasons.append(f"Guardrail: {guard['guardrailNote']}")

                swap_rows.append(
                    {
                        "subInId": int(bin_p["playerId"]),
                        "subIn": bin_p["playerName"],
                        "subInArch": bin_p["archetype"],
                        "subInGatorade": round(float(bin_p["gatoradeScore"]), 1),
                        "subInHeight": format_height(bin_p["heightInches"]),
                        "subInWingspan": round(float(bin_p["wingspanInches"]), 1) if pd.notna(bin_p["wingspanInches"]) else np.nan,
                        "subInSpeed": round(float(bin_p["avgSpeed"]), 2) if pd.notna(bin_p["avgSpeed"]) else np.nan,
                        "subOutId": out_id,
                        "subOut": bout_p["playerName"],
                        "subOutGatorade": round(float(bout_p["gatoradeScore"]), 1),
                        "talentDiff": round(talent_diff, 1),
                        "gatoradeDiff": round(gat_diff, 1),
                        "matchupBonus": round(matchup_pts, 2),
                        "starAttackBonus": round(star_attack_bonus, 2),
                        "rawNetSwing100": round(raw_net_swing, 2),
                        "rimProtectorsAfter": guard["rimProtectorsAfter"],
                        "shootersAfter": guard["shootersAfter"],
                        "guardrailPenalty": guard["guardrailPenalty"],
                        "guardrailFlags": guard["guardrailFlags"],
                        "estNetSwing100": round(est_net_swing, 2),
                        "targetOpp": best_target_name,
                        "rationale": " | ".join(reasons) if reasons else "Balanced rotation refresh",
                    }
                )

        swaps_df = pd.DataFrame(swap_rows).sort_values("estNetSwing100", ascending=False).reset_index(drop=True)
        # Also provide top unique sub-in candidates (best swap per bench player)
        top_unique_in = swaps_df.drop_duplicates(subset=["subInId"], keep="first").reset_index(drop=True)

        return {
            "context": {
                "seasonYear": season_year,
                "ownTeam": own_team,
                "oppTeam": opp_team,
                "period": game_period,
                "clockSec": clock_sec,
                "scoreMargin": score_margin,
                "ownStarsOn": own_stars_on,
                "oppStarsOn": opp_stars_on,
                "oppStarsResting": opp_stars_off,
                "isStarRestingWindow": bool(is_star_resting_window),
                "ownAvgNet": round(own_avg_net, 2),
                "oppAvgNet": round(opp_avg_net, 2),
                "ownAvgGatorade": round(own_avg_gat, 1),
                "oppAvgGatorade": round(opp_avg_gat, 1),
                "oppMinGatorade": round(opp_min_gat, 1),
                "ownRimProtectorsOn": int(own_rim_on),
                "ownShootersOn": int(own_shooters_on),
                "oppRimProtectorsOn": int(opp_rim_on),
                "oppShootersOn": int(opp_shooters_on),
            },
            "ownOnCourt": own_on[
                ["playerId", "playerName", "archetype", "isStar", "gatoradeScore", "contMin", "cumMin", "fouls", "heightInches", "wingspanInches", "avgSpeed", "netRating"]
            ],
            "oppOnCourt": opp_on[
                ["playerId", "playerName", "archetype", "isStar", "gatoradeScore", "contMin", "cumMin", "fouls", "heightInches", "wingspanInches", "avgSpeed", "netRating"]
            ],
            "allSwapRecommendations": swaps_df,
            "topSubInRecommendations": top_unique_in,
        }
