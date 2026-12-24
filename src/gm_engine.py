"""Front Office (GM) War Room Analytics: Roster Stress Test, Trade Fit Simulator & Specialist Finder."""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd

from src.lineup_guardrails import (
    evaluate_lineup_guardrails,
    is_perimeter_shooter,
    is_rim_protector,
)
from src.opponent_scouting import get_opponent_rotation_windows, get_team_vulnerability_card

HUNTABLE_EFG_DELTA = 0.025
HUNTABLE_MIN_FGA = 75
CLUTCH_FT_SAFE_MIN = 0.72


def _latest_resilience_slice(resilience_df: pd.DataFrame, season_year: str) -> pd.DataFrame:
    if resilience_df is None or resilience_df.empty:
        return pd.DataFrame(columns=["playerId", "staminaResilience", "tiredEFGResid", "freshEFGResid"])
    sub = resilience_df[resilience_df["seasonYear"] == season_year]
    if sub.empty:
        sub = resilience_df.sort_values("seasonYear").drop_duplicates("playerId", keep="last")
    return sub[["playerId", "staminaResilience", "tiredEFGResid", "freshEFGResid"]].drop_duplicates("playerId")


def _clutch_ft_slice(clutch_ft_df: pd.DataFrame, season_year: str) -> pd.DataFrame:
    if clutch_ft_df is None or clutch_ft_df.empty:
        return pd.DataFrame(columns=["playerId", "shrunkClutchFtPct", "targetabilityScore", "inboundSafetyScore"])
    sub = clutch_ft_df[clutch_ft_df["seasonYear"] == season_year]
    if sub.empty:
        sub = clutch_ft_df.sort_values("seasonYear").drop_duplicates("playerId", keep="last")
    cols = [c for c in ["playerId", "shrunkClutchFtPct", "targetabilityScore", "inboundSafetyScore"] if c in sub.columns]
    return sub[cols].drop_duplicates("playerId")


def _enrich_players(
    players_df: pd.DataFrame,
    season_year: str,
    clutch_ft_df: pd.DataFrame,
    resilience_df: pd.DataFrame,
    h2h_def_cards_df: pd.DataFrame,
    h2h_off_cards_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Attach Clutch FT, Banister stamina resilience, and 1v1 H2H cards to a player table."""
    df = players_df.copy()
    df["playerId"] = df["playerId"].astype(int)

    ft_sub = _clutch_ft_slice(clutch_ft_df, season_year)
    res_sub = _latest_resilience_slice(resilience_df, season_year)

    df = df.merge(ft_sub, on="playerId", how="left")
    df = df.merge(res_sub, on="playerId", how="left")

    if h2h_def_cards_df is not None and not h2h_def_cards_df.empty:
        def_cols = [
            c
            for c in ["defId", "vsTallerFGA", "vsTallerEfgDelta", "vsTallerPts100Delta", "defPts100VsOffBase"]
            if c in h2h_def_cards_df.columns
        ]
        def_sub = h2h_def_cards_df[def_cols].rename(columns={"defId": "playerId"}).drop_duplicates("playerId")
        df = df.merge(def_sub, on="playerId", how="left")
    else:
        for col in ["vsTallerFGA", "vsTallerEfgDelta", "vsTallerPts100Delta", "defPts100VsOffBase"]:
            df[col] = np.nan

    if h2h_off_cards_df is not None and not h2h_off_cards_df.empty:
        off_cols = [
            c
            for c in ["offId", "sizeMismatchEfgBoost", "sizeMismatchPts100Boost", "pts100VsShortDef"]
            if c in h2h_off_cards_df.columns
        ]
        off_sub = h2h_off_cards_df[off_cols].rename(columns={"offId": "playerId"}).drop_duplicates("playerId")
        df = df.merge(off_sub, on="playerId", how="left")

    df["shrunkClutchFtPct"] = df["shrunkClutchFtPct"].fillna(0.77)
    df["targetabilityScore"] = df.get("targetabilityScore", pd.Series(0.5, index=df.index)).fillna(0.5)
    df["inboundSafetyScore"] = df.get("inboundSafetyScore", df["shrunkClutchFtPct"] * 100.0).fillna(77.0)
    df["staminaResilience"] = df["staminaResilience"].fillna(0.0)
    df["vsTallerFGA"] = df["vsTallerFGA"].fillna(0.0)
    df["vsTallerEfgDelta"] = df["vsTallerEfgDelta"].fillna(0.0)
    df["vsTallerPts100Delta"] = df["vsTallerPts100Delta"].fillna(0.0)
    df["defPts100VsOffBase"] = df["defPts100VsOffBase"].fillna(0.0)

    df["isRimProtector"] = df.apply(is_rim_protector, axis=1)
    df["isPerimeterShooter"] = df.apply(is_perimeter_shooter, axis=1)
    df["isPlayoffHunted"] = (df["vsTallerFGA"] >= HUNTABLE_MIN_FGA) & (df["vsTallerEfgDelta"] >= HUNTABLE_EFG_DELTA)
    df["isClutchFtLiability"] = df["shrunkClutchFtPct"] < CLUTCH_FT_SAFE_MIN
    return df


def _evaluate_five_man_combos(rotation_df: pd.DataFrame) -> pd.DataFrame:
    """Evaluate all 5-man combinations from the supplied rotation DataFrame."""
    if len(rotation_df) < 5:
        return pd.DataFrame()

    rows = []
    recs = rotation_df.to_dict("records")
    for combo in combinations(recs, 5):
        cdf = pd.DataFrame(combo)
        g = evaluate_lineup_guardrails(cdf)
        avg_net = float(cdf["shrunkNetRating"].mean())
        min_ft = float(cdf["shrunkClutchFtPct"].min())
        ft_penalty = max(0.0, (CLUTCH_FT_SAFE_MIN - min_ft) * 20.0)
        hunted_cnt = int(cdf["isPlayoffHunted"].sum())
        avg_res = float(cdf["staminaResilience"].mean())
        ft_ok = min_ft >= CLUTCH_FT_SAFE_MIN
        is_balanced = bool(g["hasRimProtection"] and g["hasAdequateSpacing"] and ft_ok)
        composite = avg_net - float(g["guardrailPenalty"]) - 0.5 * ft_penalty - 0.4 * hunted_cnt

        rows.append(
            {
                "lineupNames": " • ".join(str(r["playerName"]).split()[-1] for r in combo),
                "fullNames": ", ".join(str(r["playerName"]) for r in combo),
                "playerIds": [int(r["playerId"]) for r in combo],
                "avgShrunkNetRtg": round(avg_net, 2),
                "rimProtectors": int(g["rimProtectorsAfter"]),
                "shooters": int(g["shootersAfter"]),
                "minClutchFtPct": round(min_ft, 3),
                "huntedDefenders": hunted_cnt,
                "avgResilience": round(avg_res, 2),
                "guardrailPenalty": float(g["guardrailPenalty"]),
                "guardrailFlags": g["guardrailFlags"] + ([] if ft_ok else ["CLUTCH_FT_TARGET"]),
                "isFullyBalanced": is_balanced,
                "closingScore": round(composite, 2),
            }
        )
    return pd.DataFrame(rows).sort_values(["isFullyBalanced", "closingScore"], ascending=[False, False]).reset_index(drop=True)


def _select_team_rotation(
    profiles_df: pd.DataFrame,
    team_tricode: str,
    season_year: str,
    top_n_rotation: int = 9,
) -> pd.DataFrame:
    sub = profiles_df[(profiles_df["seasonYear"] == season_year) & (profiles_df["teamTricode"] == team_tricode)].copy()
    if sub.empty:
        sub = profiles_df[profiles_df["teamTricode"] == team_tricode].sort_values("seasonYear").drop_duplicates("playerId", keep="last")
    rot = sub[sub["isRotation"] == True].copy()
    if len(rot) < 5:
        rot = sub.copy()
    return rot.sort_values(["minPerGame", "shrunkNetRating"], ascending=False).head(top_n_rotation).reset_index(drop=True)


def audit_team_roster(
    team_tricode: str,
    season_year: str,
    profiles_df: pd.DataFrame,
    clutch_ft_df: pd.DataFrame,
    resilience_df: pd.DataFrame,
    h2h_def_cards_df: pd.DataFrame,
    vuln_df: pd.DataFrame | None = None,
    rot_df: pd.DataFrame | None = None,
    top_n_rotation: int = 9,
    custom_rotation_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Run a GM-level Closing-5, Playoff Huntability, and Non-Star Minutes stress test."""
    if custom_rotation_df is not None:
        base_rot = custom_rotation_df.copy()
    else:
        base_rot = _select_team_rotation(profiles_df, team_tricode, season_year, top_n_rotation=top_n_rotation)

    roster_df = _enrich_players(
        base_rot,
        season_year=season_year,
        clutch_ft_df=clutch_ft_df,
        resilience_df=resilience_df,
        h2h_def_cards_df=h2h_def_cards_df,
    )
    combos_df = _evaluate_five_man_combos(roster_df)

    total_combos = int(len(combos_df))
    viable_df = combos_df[combos_df["isFullyBalanced"]] if not combos_df.empty else pd.DataFrame()
    viable_count = int(len(viable_df))

    best_overall = combos_df.sort_values("closingScore", ascending=False).iloc[0].to_dict() if not combos_df.empty else {}
    best_balanced = viable_df.iloc[0].to_dict() if not viable_df.empty else {}
    hunted_df = roster_df[roster_df["isPlayoffHunted"]].sort_values("vsTallerEfgDelta", ascending=False).reset_index(drop=True)

    non_star_gap = 0.0
    if rot_df is not None and not rot_df.empty:
        try:
            rot_info = get_opponent_rotation_windows(rot_df, team_tricode, season_year=season_year)
            non_star_gap = float(rot_info.get("nonStarNetRatingGap", 0.0) or 0.0)
        except Exception:
            non_star_gap = 0.0

    vuln_card = {}
    if vuln_df is not None and not vuln_df.empty:
        try:
            vuln_card = get_team_vulnerability_card(vuln_df, team_tricode, season_year=season_year)
        except Exception:
            vuln_card = {}

    rim_cnt = int(roster_df["isRimProtector"].sum())
    sht_cnt = int(roster_df["isPerimeterShooter"].sum())
    ft_liab_cnt = int(roster_df["isClutchFtLiability"].sum())

    diagnoses: list[str] = []
    if rim_cnt == 0:
        diagnoses.append("Structural Gap: 0 rotation Rim Protectors — closing units surrender paint rim pressure.")
    if sht_cnt < 3:
        diagnoses.append(f"Structural Gap: Only {sht_cnt} rotation perimeter shooters — cannot space a 5-man closing lineup.")
    if viable_count == 0:
        diagnoses.append(
            "GM Roster Defect: 0 of "
            f"{total_combos} top-rotation 5-man lineups simultaneously pass Rim Protection, ≥3 Shooters, and ≥72% Clutch FT safety."
        )
    else:
        diagnoses.append(
            f"Roster Construction OK: {viable_count}/{total_combos} closing 5s pass all guardrails "
            f"(best balanced closing score: {best_balanced.get('closingScore', 0.0):+.2f})."
        )
    if not hunted_df.empty:
        names = ", ".join(hunted_df["playerName"].head(3).tolist())
        diagnoses.append(f"Playoff Hunt Risk: {names} give up ≥+2.5% eFG vs. taller scorers (`vsTallerFGA ≥ 75`).")
    if non_star_gap <= -5.0:
        diagnoses.append(f"Bench Bleeding: Team drops {non_star_gap:+.1f} NetRtg when stars sit — upgrade 2nd-unit anchor.")

    return {
        "teamTricode": team_tricode,
        "seasonYear": season_year,
        "rosterAuditDf": roster_df,
        "combosDf": combos_df,
        "totalCombos": total_combos,
        "viableBalancedCount": viable_count,
        "rimProtectorCount": rim_cnt,
        "shooterCount": sht_cnt,
        "ftLiabilityCount": ft_liab_cnt,
        "bestOverallClosing": best_overall,
        "bestBalancedClosing": best_balanced,
        "huntedPlayersDf": hunted_df,
        "nonStarNetRatingGap": round(non_star_gap, 2),
        "vulnerabilityCard": vuln_card,
        "gmDiagnoses": diagnoses,
    }


def simulate_roster_swap(
    own_team: str,
    out_player_id: int,
    in_player_id: int,
    season_year: str,
    profiles_df: pd.DataFrame,
    clutch_ft_df: pd.DataFrame,
    resilience_df: pd.DataFrame,
    h2h_def_cards_df: pd.DataFrame,
    h2h_off_cards_df: pd.DataFrame,
    vuln_df: pd.DataFrame | None = None,
    rot_df: pd.DataFrame | None = None,
    rival_teams: list[str] | None = None,
    top_n_rotation: int = 9,
) -> dict[str, Any]:
    """Simulate swapping one rotation player for any league target and score roster & contender impact."""
    base_rot = _select_team_rotation(profiles_df, own_team, season_year, top_n_rotation=top_n_rotation)
    out_rows = profiles_df[(profiles_df["seasonYear"] == season_year) & (profiles_df["playerId"] == int(out_player_id))]
    in_rows = profiles_df[(profiles_df["seasonYear"] == season_year) & (profiles_df["playerId"] == int(in_player_id))]
    if out_rows.empty:
        out_rows = profiles_df[profiles_df["playerId"] == int(out_player_id)].tail(1)
    if in_rows.empty:
        in_rows = profiles_df[profiles_df["playerId"] == int(in_player_id)].tail(1)
    if out_rows.empty or in_rows.empty:
        raise ValueError("Selected outgoing or incoming player was not found in player_profiles.")

    out_enriched = _enrich_players(out_rows.head(1), season_year, clutch_ft_df, resilience_df, h2h_def_cards_df, h2h_off_cards_df).iloc[0]
    in_enriched = _enrich_players(in_rows.head(1), season_year, clutch_ft_df, resilience_df, h2h_def_cards_df, h2h_off_cards_df).iloc[0]

    before = audit_team_roster(
        own_team,
        season_year,
        profiles_df,
        clutch_ft_df,
        resilience_df,
        h2h_def_cards_df,
        vuln_df=vuln_df,
        rot_df=rot_df,
        top_n_rotation=top_n_rotation,
        custom_rotation_df=base_rot,
    )

    swapped_rot = base_rot[base_rot["playerId"].astype(int) != int(out_player_id)].copy()
    in_copy = in_rows.head(1).copy()
    in_copy["teamTricode"] = own_team
    swapped_rot = pd.concat([swapped_rot, in_copy], ignore_index=True).drop_duplicates("playerId")

    after = audit_team_roster(
        own_team,
        season_year,
        profiles_df,
        clutch_ft_df,
        resilience_df,
        h2h_def_cards_df,
        vuln_df=vuln_df,
        rot_df=rot_df,
        top_n_rotation=top_n_rotation,
        custom_rotation_df=swapped_rot,
    )

    before_best = float((before["bestOverallClosing"] or {}).get("closingScore", 0.0))
    after_best = float((after["bestOverallClosing"] or {}).get("closingScore", 0.0))
    viable_delta = int(after["viableBalancedCount"] - before["viableBalancedCount"])

    # Contender H2H & Late-Game Vulnerability Matchup Check
    rival_rows = []
    for rival in (rival_teams or ["OKC", "BOS", "CLE", "DEN"]):
        if rival == own_team or vuln_df is None or vuln_df.empty:
            continue
        try:
            vc = get_team_vulnerability_card(vuln_df, rival, season_year=season_year)
        except Exception:
            continue
        rival_rot = _select_team_rotation(profiles_df, rival, season_year, top_n_rotation=8)
        perim_guards = rival_rot[rival_rot["heightInches"] <= 77]
        avg_rival_perim_ht = float(perim_guards["heightInches"].mean()) if not perim_guards.empty else float(rival_rot["heightInches"].mean())
        in_ht_edge = float(in_enriched["heightInches"]) - avg_rival_perim_ht
        out_ht_edge = float(out_enriched["heightInches"]) - avg_rival_perim_ht

        tactic = str(vc.get("primaryAttackTactic", ""))
        fit_note = "Neutral"
        if in_enriched["isRimProtector"] and not out_enriched["isRimProtector"]:
            fit_note = f"Adds Closing Rim Protection vs {rival}"
        elif "3PT" in tactic and bool(in_enriched["isPerimeterShooter"]):
            fit_note = f"Exploits {rival} Weak Late 3P% ({vc['oppLate3pPctAllowed']:.1%})"
        elif "Rim" in tactic and in_ht_edge >= 2.0:
            fit_note = f"Size Edge ({in_ht_edge:+.1f} in) Attacks {rival} Rim"
        elif "FT" in tactic and not bool(in_enriched["isClutchFtLiability"]):
            fit_note = f"Clutch FT Safe ({in_enriched['shrunkClutchFtPct']:.1%}) in Late-Foul Series"
        elif in_ht_edge > out_ht_edge + 1.5:
            fit_note = f"Upgrades Perimeter Length ({in_ht_edge - out_ht_edge:+.1f} in vs {rival} guards)"

        rival_rows.append(
            {
                "rival": rival,
                "rivalVulnerabilityScore": float(vc.get("vulnerabilityScore", 0.0)),
                "rivalPrimaryWeakness": tactic,
                "inHeightEdgeVsRivalGuardsIn": round(in_ht_edge, 1),
                "matchupVerdict": fit_note,
            }
        )

    return {
        "ownTeam": own_team,
        "seasonYear": season_year,
        "outPlayer": out_enriched.to_dict(),
        "inPlayer": in_enriched.to_dict(),
        "beforeAudit": before,
        "afterAudit": after,
        "closingScoreDelta": round(after_best - before_best, 2),
        "viableBalancedDelta": viable_delta,
        "netRtgDelta": round(float(in_enriched["shrunkNetRating"] - out_enriched["shrunkNetRating"]), 2),
        "resilienceDelta": round(float(in_enriched["staminaResilience"] - out_enriched["staminaResilience"]), 2),
        "clutchFtDelta": round(float(in_enriched["shrunkClutchFtPct"] - out_enriched["shrunkClutchFtPct"]), 3),
        "guardrailRepaired": bool(before["viableBalancedCount"] == 0 and after["viableBalancedCount"] > 0),
        "contenderFitDf": pd.DataFrame(rival_rows),
    }


def find_gm_specialists(
    season_year: str,
    profiles_df: pd.DataFrame,
    clutch_ft_df: pd.DataFrame,
    resilience_df: pd.DataFrame,
    h2h_def_cards_df: pd.DataFrame,
    h2h_off_cards_df: pd.DataFrame,
    category: str = "ALL",
    exclude_team: str | None = None,
    min_mpg: float = 12.0,
    max_mpg: float = 34.0,
    top_n: int = 25,
) -> pd.DataFrame:
    """Surface league-wide undervalued role specialists (stamina, length outliers, clutch FT 3&D)."""
    sub = profiles_df[profiles_df["seasonYear"] == season_year].copy()
    sub = sub[(sub["minPerGame"] >= min_mpg) & (sub["minPerGame"] <= max_mpg)].copy()
    if exclude_team:
        sub = sub[sub["teamTricode"] != exclude_team]
    if sub.empty:
        return pd.DataFrame()

    # Compute archetype medians across full season before filtering to keep peer benchmarks fair
    full_s = profiles_df[profiles_df["seasonYear"] == season_year]
    arch_med = full_s.groupby("archetype")[["heightInches", "wingspanInches", "avgSpeed"]].median().rename(
        columns={
            "heightInches": "archMedHeight",
            "wingspanInches": "archMedWingspan",
            "avgSpeed": "archMedSpeed",
        }
    )
    sub = sub.merge(arch_med, on="archetype", how="left")
    sub["heightVsPeerIn"] = (sub["heightInches"] - sub["archMedHeight"]).round(1)
    sub["wingspanVsPeerIn"] = (sub["wingspanInches"] - sub["archMedWingspan"]).round(1)
    sub["speedVsPeerMph"] = (sub["avgSpeed"] - sub["archMedSpeed"]).round(2)

    df = _enrich_players(
        sub,
        season_year=season_year,
        clutch_ft_df=clutch_ft_df,
        resilience_df=resilience_df,
        h2h_def_cards_df=h2h_def_cards_df,
        h2h_off_cards_df=h2h_off_cards_df,
    )

    df["workhorseScore"] = df["staminaResilience"] * 45.0 + df["shrunkNetRating"] * 0.5
    df["lengthOutlierScore"] = (
        df["heightVsPeerIn"].clip(lower=0) * 1.5
        + df["wingspanVsPeerIn"].clip(lower=0) * 1.0
        + np.where(df["speedVsPeerMph"] >= -0.10, 2.0, -3.0)
        + df["shrunkNetRating"] * 0.3
    )
    df["unhackable3DScore"] = (
        (df["shrunkClutchFtPct"] - 0.75) * 40.0
        + df["fg3aShare"] * 12.0
        - df["defPts100VsOffBase"].clip(lower=-15, upper=15) * 0.25
        + np.where(df["isPlayoffHunted"], -4.0, 2.0)
    )

    if category == "STAMINA_WORKHORSES":
        df = df.sort_values("workhorseScore", ascending=False)
    elif category == "LENGTH_OUTLIERS":
        df = df[(df["heightVsPeerIn"] >= 1.5) | (df["wingspanVsPeerIn"] >= 2.0)].sort_values("lengthOutlierScore", ascending=False)
    elif category == "CLOSING_3D_FT":
        df = df[(df["fg3aShare"] >= 0.28) & (df["shrunkClutchFtPct"] >= 0.78)].sort_values("unhackable3DScore", ascending=False)
    else:
        df["gmCompositeScore"] = (
            0.35 * df["workhorseScore"] + 0.35 * df["lengthOutlierScore"] + 0.30 * df["unhackable3DScore"]
        )
        df = df.sort_values("gmCompositeScore", ascending=False)

    return df.head(top_n).reset_index(drop=True)
