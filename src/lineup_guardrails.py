"""Lineup balance guardrails, Hydration Sponsor timeout triggers, and live H2H attack alerts."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from src.fatigue_gatorade import compute_gatorade_score

# Calibrated from data/processed/player_profiles.parquet (2,224 player-seasons):
# - Rim-Protecting Bigs have 25th pct blkPer36 = 1.2 (median 1.7); overall 75th pct = 1.0.
# - Perimeter shooters (3&D, Guards, Stretch Bigs) have fg3aShare >= 0.28 and >= 2.0 3PA/36.
RIM_PROTECTOR_BLK_PER36 = 1.2
PERIMETER_SHOOTER_FG3A_SHARE = 0.28
PERIMETER_SHOOTER_FG3A_PER36 = 2.0

PERIMETER_DEFENDER_MAX_HEIGHT_IN = 79.0
PERIMETER_ARCHETYPES = frozenset(
    {
        "Primary Ball-Handler",
        "Combo / Connector Guard",
        "3&D / Perimeter Wing",
    }
)

# Banister ~90s-120s real-time timeout recovery model (105s mid-point)
TIMEOUT_RECOVERY_BENCH_SEC = 105.0
TIMEOUT_ACUTE_RETENTION = 0.75


def _fmt_height(inches: float | int | None) -> str:
    if inches is None or pd.isna(inches):
        return "N/A"
    inches_i = int(round(float(inches)))
    return f"{inches_i // 12}'{inches_i % 12}\""


def is_rim_protector(player_row: Mapping[str, Any] | pd.Series) -> bool:
    """Return True if player provides rim protection via archetype or blkPer36 >= 1.2."""
    arch = str(player_row.get("archetype", "") or "")
    blk = float(player_row.get("blkPer36", 0.0) or 0.0)
    return arch == "Rim-Protecting Big" or blk >= RIM_PROTECTOR_BLK_PER36


def is_perimeter_shooter(player_row: Mapping[str, Any] | pd.Series) -> bool:
    """Return True if player provides perimeter spacing via fg3aShare >= 0.28 and volume."""
    share_raw = player_row.get("fg3aShare", 0.0)
    share = 0.0 if share_raw is None or pd.isna(share_raw) else float(share_raw)
    if share < PERIMETER_SHOOTER_FG3A_SHARE:
        return False
    fg3a_raw = player_row.get("fg3aPer36", np.nan)
    if fg3a_raw is None or pd.isna(fg3a_raw):
        return True
    return float(fg3a_raw) >= PERIMETER_SHOOTER_FG3A_PER36


def evaluate_lineup_guardrails(
    lineup_df: pd.DataFrame,
    rim_penalty: float = 2.50,
    spacing_penalty_per_shortfall: float = 1.25,
    min_rim_protectors: int = 1,
    min_shooters: int = 3,
) -> dict[str, Any]:
    """
    Inspect a 5-man lineup (typically after an [out -> in] substitution) for rim-protection
    and floor-spacing balance, returning counts, penalty breakdown, and guardrail flags.
    """
    if lineup_df is None or lineup_df.empty:
        return {
            "rimProtectorsAfter": 0,
            "shootersAfter": 0,
            "hasRimProtection": False,
            "hasAdequateSpacing": False,
            "rimPenalty": round(float(rim_penalty), 2),
            "spacingPenalty": round(float(spacing_penalty_per_shortfall * min_shooters), 2),
            "guardrailPenalty": round(float(rim_penalty + spacing_penalty_per_shortfall * min_shooters), 2),
            "guardrailFlags": ["NO_RIM_PROTECTION", f"LOW_SPACING_0_OF_{min_shooters}_SHOOTERS"],
            "guardrailNote": "Incomplete lineup",
        }

    rim_count = sum(1 for _, r in lineup_df.iterrows() if is_rim_protector(r))
    shooter_count = sum(1 for _, r in lineup_df.iterrows() if is_perimeter_shooter(r))

    has_rim = rim_count >= int(min_rim_protectors)
    has_spacing = shooter_count >= int(min_shooters)

    rim_pen = float(rim_penalty) if not has_rim else 0.0
    shooter_shortfall = max(0, int(min_shooters) - shooter_count)
    spacing_pen = float(spacing_penalty_per_shortfall) * shooter_shortfall
    total_pen = rim_pen + spacing_pen

    flags: list[str] = []
    notes: list[str] = []
    if not has_rim:
        flags.append("NO_RIM_PROTECTION")
        notes.append(f"0 rim protectors (-{rim_pen:.2f} Net)")
    if not has_spacing:
        flags.append(f"LOW_SPACING_{shooter_count}_OF_{min_shooters}_SHOOTERS")
        notes.append(f"Only {shooter_count}/{min_shooters} shooters (-{spacing_pen:.2f} Net)")

    return {
        "rimProtectorsAfter": int(rim_count),
        "shootersAfter": int(shooter_count),
        "hasRimProtection": bool(has_rim),
        "hasAdequateSpacing": bool(has_spacing),
        "rimPenalty": round(rim_pen, 2),
        "spacingPenalty": round(spacing_pen, 2),
        "guardrailPenalty": round(total_pen, 2),
        "guardrailFlags": flags,
        "guardrailNote": "; ".join(notes),
    }


def _dedupe_latest_profiles(
    profiles_df: pd.DataFrame | None,
    season_year: str | None = None,
) -> pd.DataFrame:
    if profiles_df is None or profiles_df.empty:
        return pd.DataFrame()
    df = profiles_df
    if season_year is not None and "seasonYear" in df.columns:
        sub = df[df["seasonYear"] == season_year]
        if not sub.empty:
            df = sub
    if "seasonYear" in df.columns:
        df = df.sort_values("seasonYear")
    return df.drop_duplicates("playerId", keep="last").copy()


def evaluate_timeout_trigger(
    own_on_ids: list[int],
    fatigue_state: dict[int, dict[str, float]] | None,
    opp_scoring_run: int,
    margin: int,
    period: int,
    clock_sec: float,
    timeouts_remaining: int,
    profiles_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """
    Evaluate whether a coach should call a timeout for a Hydration Sponsor "Free Stamina Reset"
    and to halt an opponent scoring run, using Banister fatigue/recovery dynamics.
    """
    fat_map = fatigue_state or {}
    prof_latest = _dedupe_latest_profiles(profiles_df)
    prof_lookup: dict[int, pd.Series] = {}
    if not prof_latest.empty and "playerId" in prof_latest.columns:
        prof_lookup = {int(r["playerId"]): r for _, r in prof_latest.iterrows()}

    curr_scores: list[float] = []
    gains: list[float] = []
    star_scores: list[float] = []
    fatigued_names: list[str] = []

    for pid in own_on_ids:
        pid_i = int(pid)
        st = fat_map.get(pid_i, {})
        c_sec = float(st.get("contSec", 240.0))
        t_sec = float(st.get("cumSec", 600.0))
        b_sec = float(st.get("recentBenchSec", 0.0))

        p_row = prof_lookup.get(pid_i)
        age = float(p_row.get("age", 26.0) or 26.0) if p_row is not None else 26.0
        usg = float(p_row.get("usgPct", 0.20) or 0.20) if p_row is not None else 0.20

        curr_g = float(compute_gatorade_score(c_sec, t_sec, b_sec, age=age, usg_pct=usg))
        # Banister ~105s real-time timeout recovery (acute cooldown + bench rest credit)
        after_g = float(
            compute_gatorade_score(
                c_sec * TIMEOUT_ACUTE_RETENTION,
                t_sec,
                b_sec + TIMEOUT_RECOVERY_BENCH_SEC,
                age=age,
                usg_pct=usg,
            )
        )
        gain = max(0.0, after_g - curr_g)
        curr_scores.append(curr_g)
        gains.append(gain)

        p_name = str(p_row["playerName"]) if p_row is not None and "playerName" in p_row else f"Player {pid_i}"
        if p_row is not None and bool(p_row.get("isStar", False)):
            star_scores.append(curr_g)
        if curr_g < 55.0:
            fatigued_names.append(f"{p_name} ({curr_g:.0f})")

    avg_hydration = float(np.mean(curr_scores)) if curr_scores else 80.0
    min_hydration = float(np.min(curr_scores)) if curr_scores else 80.0
    est_gain = float(np.mean(gains)) if gains else 0.0
    star_avg = float(np.mean(star_scores)) if star_scores else None
    star_min = float(np.min(star_scores)) if star_scores else None

    opp_run = max(0, int(opp_scoring_run))
    to_rem = max(0, int(timeouts_remaining))
    clk = float(clock_sec)
    per = int(period)
    m = int(margin)

    if to_rem <= 0:
        return {
            "shouldCallTimeout": False,
            "urgency": "LOW",
            "avgHydration": round(avg_hydration, 1),
            "minHydration": round(min_hydration, 1),
            "starAvgHydration": round(star_avg, 1) if star_avg is not None else None,
            "oppScoringRun": opp_run,
            "estimatedHydrationGain": round(est_gain, 1),
            "timeoutsRemaining": to_rem,
            "fatiguedPlayers": fatigued_names,
            "rationale": f"No timeouts remaining (Hydration Sponsor avg {avg_hydration:.1f}, opp run {opp_run}-0).",
        }

    # Avoid burning timeouts in late-game blowouts or with < 18s left unless protecting/advancing
    is_garbage_time = (per >= 4 and clk <= 180.0 and abs(m) >= 22)
    conserve_last_late = (per >= 4 and clk <= 150.0 and abs(m) <= 6 and to_rem == 1)

    should_call = False
    urgency = "LOW"
    triggers: list[str] = []

    if not is_garbage_time:
        star_redline = (star_min is not None) and (star_min < 45.0)
        star_fatigued = (star_min is not None) and (star_min < 54.0)

        high_cond = (
            (opp_run >= 10)
            or (opp_run >= 8 and avg_hydration < 68.0)
            or (opp_run >= 6 and avg_hydration < 55.0)
            or (avg_hydration < 45.0 and clk > 24.0)
            or (star_redline and opp_run >= 5 and clk > 24.0)
        )
        med_cond = (
            (avg_hydration < 55.0 and not conserve_last_late)
            or (opp_run >= 6 and avg_hydration < 72.0 and not conserve_last_late)
            or (opp_run >= 8 and conserve_last_late)
            or (star_fatigued and opp_run >= 4 and not conserve_last_late)
        )

        if high_cond and (not conserve_last_late or opp_run >= 8 or avg_hydration < 45.0):
            should_call = True
            urgency = "HIGH"
        elif med_cond:
            should_call = True
            urgency = "MEDIUM"

    if opp_run >= 6:
        triggers.append(f"opponent {opp_run}-0 run")
    if avg_hydration < 55.0:
        triggers.append(f"unit Hydration Sponsor avg {avg_hydration:.1f} (< 55 threshold)")
    elif avg_hydration < 65.0 and opp_run >= 6:
        triggers.append(f"unit Hydration Sponsor draining ({avg_hydration:.1f})")
    if star_min is not None and star_min < 54.0:
        triggers.append(f"star Hydration Sponsor at {star_min:.0f}")

    if should_call:
        cause = " + ".join(triggers) if triggers else f"Hydration Sponsor avg {avg_hydration:.1f}"
        rationale = (
            f"{urgency} TIMEOUT TRIGGER: {cause}. Calling timeout activates a Free Stamina Reset "
            f"(+{est_gain:.1f} avg Hydration Sponsor recovery over ~105s pause; {to_rem} TO left)."
        )
    elif is_garbage_time:
        rationale = f"Hold timeout: late blowout margin ({m:+d}) with {clk:.0f}s left."
    elif conserve_last_late:
        rationale = (
            f"Conserve final timeout in Q{per} ({clk:.0f}s, margin {m:+d}) for end-game advance/inbound "
            f"(Hydration Sponsor avg {avg_hydration:.1f}, opp run {opp_run})."
        )
    else:
        rationale = (
            f"Hold timeout: Hydration Sponsor avg {avg_hydration:.1f} is stable and opp run ({opp_run}) is below trigger."
        )

    return {
        "shouldCallTimeout": bool(should_call),
        "urgency": urgency,
        "avgHydration": round(avg_hydration, 1),
        "minHydration": round(min_hydration, 1),
        "starAvgHydration": round(star_avg, 1) if star_avg is not None else None,
        "oppScoringRun": opp_run,
        "estimatedHydrationGain": round(est_gain, 1),
        "timeoutsRemaining": to_rem,
        "fatiguedPlayers": fatigued_names,
        "rationale": rationale,
    }


def detect_live_attack_alerts(
    own_on_ids: list[int],
    opp_on_ids: list[int],
    profiles_df: pd.DataFrame,
    h2h_defender_cards_df: pd.DataFrame,
    threshold_height_in: float = 2.0,
    min_games: int = 10,
    own_bench_ids: list[int] | None = None,
    season_year: str | None = None,
    min_taller_fga: int | None = None,
    max_alerts: int = 5,
) -> list[dict[str, Any]]:
    """
    Detect live 'Attack Matchup Now' alerts when opponent perimeter defenders on court
    have documented H2H vulnerability vs. taller/longer scorers and own_team has a
    qualified taller/longer attacker on court (or on the bench).
    """
    if (
        profiles_df is None
        or profiles_df.empty
        or h2h_defender_cards_df is None
        or h2h_defender_cards_df.empty
        or not opp_on_ids
    ):
        return []

    prof_latest = _dedupe_latest_profiles(profiles_df, season_year=season_year)
    if prof_latest.empty:
        return []

    eff_min_fga = int(min_taller_fga) if min_taller_fga is not None else max(50, int(min_games) * 10)
    def_id_col = "defId" if "defId" in h2h_defender_cards_df.columns else "playerId"
    opp_set = {int(pid) for pid in opp_on_ids}

    opp_cards = h2h_defender_cards_df[h2h_defender_cards_df[def_id_col].isin(opp_set)].copy()
    if opp_cards.empty:
        return []

    if "games" in opp_cards.columns:
        opp_cards = opp_cards[opp_cards["games"].fillna(0) >= int(min_games)]
    opp_cards = opp_cards[opp_cards["vsTallerFGA"].fillna(0) >= eff_min_fga]
    if opp_cards.empty:
        return []

    # Perimeter defender filter & documented vulnerability vs taller scorers
    is_perim = (opp_cards["heightInches"].fillna(99) <= PERIMETER_DEFENDER_MAX_HEIGHT_IN) | (
        opp_cards["archetype"].isin(PERIMETER_ARCHETYPES) & (opp_cards["heightInches"].fillna(99) <= 80.0)
    )
    efg_d = opp_cards["vsTallerEfgDelta"].fillna(0.0)
    pts_d = opp_cards["vsTallerPts100Delta"].fillna(0.0)
    is_vuln = ((efg_d >= 0.012) & (pts_d >= 0.0)) | ((efg_d >= 0.005) & (pts_d >= 8.0))
    vuln_defs = opp_cards[is_perim & is_vuln].copy()
    if vuln_defs.empty:
        return []

    # Candidate attackers: on-court players plus optional bench players
    on_set = {int(pid) for pid in own_on_ids}
    bench_set = {int(pid) for pid in (own_bench_ids or []) if int(pid) not in on_set}
    cand_ids = on_set | bench_set
    if not cand_ids:
        return []

    attackers = prof_latest[prof_latest["playerId"].isin(cand_ids)].copy()
    # Qualified scorers (exclude low-usage pure defensive specialists unless star/high-scoring)
    is_scorer = (
        attackers.get("isStar", pd.Series(False, index=attackers.index)).fillna(False)
        | (attackers.get("usgPct", pd.Series(0.0, index=attackers.index)).fillna(0.0) >= 0.16)
        | (attackers.get("ptsPer36", pd.Series(0.0, index=attackers.index)).fillna(0.0) >= 12.0)
        | (attackers.get("fgaPer36", pd.Series(0.0, index=attackers.index)).fillna(0.0) >= 9.0)
    )
    attackers = attackers[is_scorer].copy()
    if attackers.empty:
        return []

    alerts: list[dict[str, Any]] = []
    for _, d_row in vuln_defs.iterrows():
        d_id = int(d_row[def_id_col])
        d_h = float(d_row["heightInches"])
        d_w = float(d_row["wingspanInches"]) if pd.notna(d_row.get("wingspanInches")) else np.nan
        d_efg_boost = float(d_row.get("vsTallerEfgDelta", 0.0) or 0.0)
        d_pts_boost = float(d_row.get("vsTallerPts100Delta", 0.0) or 0.0)
        d_fga = int(round(float(d_row.get("vsTallerFGA", 0) or 0)))

        for _, a_row in attackers.iterrows():
            a_id = int(a_row["playerId"])
            a_h = float(a_row["heightInches"])
            a_w = float(a_row["wingspanInches"]) if pd.notna(a_row.get("wingspanInches")) else np.nan
            h_delta = a_h - d_h
            w_delta = (a_w - d_w) if (not np.isnan(a_w) and not np.isnan(d_w)) else np.nan

            taller_enough = h_delta >= float(threshold_height_in)
            longer_enough = (not np.isnan(w_delta)) and (w_delta >= float(threshold_height_in) + 0.5)
            if not (taller_enough or longer_enough):
                continue

            on_court = a_id in on_set
            is_star = bool(a_row.get("isStar", False))
            usg = float(a_row.get("usgPct", 0.20) or 0.20)

            # Cap height bonus so perimeter wings/forwards aren't overshadowed by immobile centers
            eff_h = min(max(0.0, h_delta), 6.0)
            eff_w = min(max(0.0, w_delta), 6.0) if not np.isnan(w_delta) else 0.0
            score = (
                max(0.0, d_efg_boost) * 100.0
                + max(0.0, d_pts_boost) * 0.25
                + eff_h * 0.45
                + eff_w * 0.30
                + (1.5 if on_court else 0.0)
                + (1.0 if is_star else 0.0)
                + usg * 5.0
            )

            w_part = f", {w_delta:+.1f}\" WS" if not np.isnan(w_delta) else ""
            loc_tag = "On Court" if on_court else "Bench Option"
            headline = (
                f"Attack Matchup Now: {a_row['playerName']} ({_fmt_height(a_h)}, {loc_tag}) "
                f"vs {d_row['playerName']} ({_fmt_height(d_h)})"
            )
            reason = (
                f"{d_row['playerName']} allows {d_efg_boost:+.1%} eFG% ({d_pts_boost:+.1f} Pts/100) "
                f"vs taller scorers over {d_fga} FGA; {a_row['playerName']} holds {h_delta:+.1f}\" Ht{w_part} edge."
            )

            alerts.append(
                {
                    "alertType": "Attack Matchup Now",
                    "attackerId": a_id,
                    "attackerName": str(a_row["playerName"]),
                    "attackerTeam": str(a_row.get("teamTricode", "")),
                    "attackerArchetype": str(a_row.get("archetype", "")),
                    "attackerHeight": _fmt_height(a_h),
                    "attackerHeightIn": round(a_h, 1),
                    "attackerWingspanIn": round(a_w, 2) if not np.isnan(a_w) else None,
                    "attackerOnCourt": bool(on_court),
                    "defenderId": d_id,
                    "defenderName": str(d_row["playerName"]),
                    "defenderTeam": str(d_row.get("teamTricode", "")),
                    "defenderArchetype": str(d_row.get("archetype", "")),
                    "defenderHeight": _fmt_height(d_h),
                    "defenderHeightIn": round(d_h, 1),
                    "defenderWingspanIn": round(d_w, 2) if not np.isnan(d_w) else None,
                    "heightDeltaIn": round(h_delta, 1),
                    "wingspanDeltaIn": round(w_delta, 2) if not np.isnan(w_delta) else None,
                    "expectedEfgBoost": round(d_efg_boost, 4),
                    "expectedPts100Boost": round(d_pts_boost, 2),
                    "defenderSampleFGA": d_fga,
                    "alertScore": round(float(score), 2),
                    "headline": headline,
                    "reason": reason,
                }
            )

    alerts.sort(key=lambda x: (-x["alertScore"], -x["expectedEfgBoost"], -x["heightDeltaIn"]))
    return alerts[: int(max_alerts)]
