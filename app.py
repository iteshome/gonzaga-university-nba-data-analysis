"""Unified NBA Coaching Workbench: End-Game Tactics (Last 5:00) & Full-Game Substitution/Hydration Sponsor Advisor."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.clutch_foul_engine import (
    evaluate_foul_up_3,
    evaluate_trailing_foul_strategy,
    load_clutch_ft_table,
    rank_foul_targets_and_inbounders,
)
from src.lineup_guardrails import detect_live_attack_alerts, evaluate_timeout_trigger
from src.live_game_connector import fetch_live_game_state, fetch_live_slate
from src.models import MODELS_DIR, PROCESSED_DIR, EndGameRecommender
from src.opponent_scouting import (
    check_upcoming_star_rest_window,
    get_opponent_rotation_windows,
    get_team_vulnerability_card,
    load_scouting_tables,
)
from src.substitution_engine import SubstitutionAdvisor, SubstitutionWeights, format_height

REPORTS_DIR = Path(__file__).resolve().parent / "reports"

st.set_page_config(
    page_title="NBA Strategy & Substitution Workbench",
    page_icon="🏀",
    layout="wide",
)


@st.cache_resource
def load_all_engines() -> dict:
    poss_df = pd.read_parquet(PROCESSED_DIR / "clutch_possessions.parquet")
    meta_df = pd.read_parquet(PROCESSED_DIR / "games_metadata.parquet")
    wp_model = joblib.load(MODELS_DIR / "wp_spline_gam.joblib")
    wp_lr = joblib.load(MODELS_DIR / "wp_logreg.joblib")
    rec = EndGameRecommender(poss_df, wp_model, wp_lr)

    profiles_df = pd.read_parquet(PROCESSED_DIR / "player_profiles.parquet")
    resilience_df = pd.read_parquet(PROCESSED_DIR / "player_stamina_resilience.parquet")
    star_off_df = pd.read_parquet(PROCESSED_DIR / "player_star_off_performance_25_26.parquet")
    p_fat_sum = pd.read_parquet(PROCESSED_DIR / "player_fatigue_summary.parquet")
    p_fat_curves = pd.read_parquet(PROCESSED_DIR / "player_fatigue_curves.parquet")
    h2h_pairs = pd.read_parquet(PROCESSED_DIR / "h2h_career_pairs.parquet")
    h2h_def_cards = pd.read_parquet(PROCESSED_DIR / "h2h_defender_cards.parquet")
    h2h_off_cards = pd.read_parquet(PROCESSED_DIR / "h2h_offender_cards.parquet")
    advisor = SubstitutionAdvisor(profiles_df, resilience_df)
    clutch_ft_df = load_clutch_ft_table()
    vuln_df, rot_df = load_scouting_tables()

    with open(REPORTS_DIR / "evaluation_summary.json", "r", encoding="utf-8") as f:
        eval_summary = json.load(f)
    with open(REPORTS_DIR / "gatorade_validation.json", "r", encoding="utf-8") as f:
        gat_val = json.load(f)
    with open(REPORTS_DIR / "substitution_backtest.json", "r", encoding="utf-8") as f:
        sub_bt = json.load(f)
    with open(REPORTS_DIR / "h2h_matchup_findings.json", "r", encoding="utf-8") as f:
        h2h_findings = json.load(f)

    return {
        "rec": rec,
        "meta": meta_df,
        "eval_summary": eval_summary,
        "advisor": advisor,
        "profiles": profiles_df,
        "resilience": resilience_df,
        "star_off": star_off_df,
        "p_fat_sum": p_fat_sum,
        "p_fat_curves": p_fat_curves,
        "h2h_pairs": h2h_pairs,
        "h2h_def_cards": h2h_def_cards,
        "h2h_off_cards": h2h_off_cards,
        "h2h_findings": h2h_findings,
        "gat_val": gat_val,
        "sub_bt": sub_bt,
        "clutch_ft": clutch_ft_df,
        "vuln_df": vuln_df,
        "rot_df": rot_df,
    }


def fmt_clock(sec: float) -> str:
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m}:{s:04.1f}" if sec < 60 else f"{m}:{int(round(s)):02d}"


def gatorade_badge(score: float) -> str:
    if score >= 80:
        return f"🟢 {score:.0f}"
    if score >= 60:
        return f"🟡 {score:.0f}"
    if score >= 40:
        return f"🟠 {score:.0f}"
    return f"🔴 {score:.0f}"


def format_guardrail_badge(row: pd.Series) -> str:
    """Format lineup spacing & rim-protection guardrail status for substitution tables."""
    pen = float(row.get("guardrailPenalty", 0.0) or 0.0)
    flags = row.get("guardrailFlags", [])
    rim = int(row.get("rimProtectorsAfter", 0) or 0)
    sht = int(row.get("shootersAfter", 0) or 0)
    if pen <= 0.0:
        return f"✅ Balanced ({rim} Rim | {sht} 3PT)"
    flag_txt = ", ".join(flags) if isinstance(flags, (list, tuple)) else str(flags)
    return f"⚠️ -{pen:.2f} [{flag_txt}]"


def render_opponent_vulnerability_card(
    vuln_df: pd.DataFrame,
    team_tricode: str,
    season_year: str | None = None,
) -> dict:
    """Render an opponent's late-game comeback vulnerability scouting card."""
    card = get_team_vulnerability_card(vuln_df, team_tricode, season_year=season_year)
    ranks = card["leagueRanks"]
    n_teams = ranks["totalTeams"]
    season_note = f"Season: **{card['seasonUsed']}**"
    if card.get("smallSampleWarning"):
        season_note += " ⚠️ *Small current-season sample (<100 clutch poss) — compare with `'ALL'` recency-weighted profile.*"

    st.markdown(f"#### 🕵️ {card['teamTricode']} Late-Game Comeback Vulnerability Scouting Card ({card['vulnerabilityTier']})")
    st.caption(season_note)

    vc1, vc2, vc3, vc4, vc5, vc6 = st.columns(6)
    vc1.metric("Vulnerability Score", f"{card['vulnerabilityScore']:.1f} / 100", f"Rank #{ranks['vulnerabilityRank']}/{n_teams}")
    vc2.metric("Late-Game TOV%", f"{card['lateTovRate']:.1%}", f"Rank #{ranks['lateTovRank']}/{n_teams} | Live TOV {card['lateLiveTovRate']:.1%}")
    vc3.metric("Opp Late 3P% Allowed", f"{card['oppLate3pPctAllowed']:.1%}", f"Rank #{ranks['opp3pAllowedRank']}/{n_teams}")
    vc4.metric("Opp Late Rim% Allowed", f"{card['oppLateRimPctAllowed']:.1%}", f"Rank #{ranks['oppRimAllowedRank']}/{n_teams}")
    vc5.metric("Team Clutch FT%", f"{card['lateFtPct']:.1%}", f"Weakest FT #{ranks['weakestFtRank']}/{n_teams}")
    vc6.metric("Lead-Blown Rate (≥5 pts)", f"{card['shrunkLeadBlownRate']:.1%}", f"Raw {card['leadBlownCount']}/{card['leadUp5Games']} | Comeback Win {card['comebackWinRate']:.1%}")

    st.info(
        f"**Primary Attack Tactic:** `{card['primaryAttackTactic']}` • "
        f"**Tactical Plan:** {', '.join(card['recommendations']) if card['recommendations'] else 'Standard execution'}\n\n"
        f"**Scouting Summary:** {card['vulnerabilitySummary']} "
        f"| **Weakest Closing Unit:** `{card['worstClosingLineup']}` ({card['worstClosingLineupNetRtg']:+.1f} NetRtg)."
    )
    return card


def render_opponent_rotation_timeline(
    rot_df: pd.DataFrame,
    team_tricode: str,
    season_year: str | None = None,
    key_prefix: str = "rot",
) -> dict:
    """Render opponent star-resting rotation timing chart (Q1-Q4 quarter-minute timeline) & window table."""
    rot_info = get_opponent_rotation_windows(rot_df, team_tricode, season_year=season_year)
    tl = rot_info["timeline"].copy()

    st.markdown(
        f"#### ⏱️ {rot_info['teamTricode']} Star-Resting Rotation Timeline "
        f"({rot_info['seasonUsed']} • Stars: **{rot_info['starNames']}**)"
    )
    st.caption(
        f"Metric: **{rot_info['primaryWindowMetric']}** | Stars-On NetRtg: **{rot_info['starOnNetRating']:+.1f}** "
        f"vs. Non-Star NetRtg: **{rot_info['nonStarNetRating']:+.1f}** (Gap: **{rot_info['nonStarNetRatingGap']:+.1f}**)"
    )

    y_col = "primaryStarOffPct" if rot_info["primaryWindowMetric"] == "Primary Star Off" else "starOffPct"
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=tl["gameElapsedMin"],
            y=tl[y_col],
            mode="lines+markers",
            name=rot_info["primaryWindowMetric"],
            line=dict(color="#ef4444", width=2.5),
            fill="tozeroy",
            fillcolor="rgba(239, 68, 68, 0.15)",
            customdata=np.stack(
                [tl["quarterLabel"], tl["clockBinLabel"], tl["starOffPct"], tl["primaryStarOffPct"], tl["avgStarsOn"]],
                axis=-1,
            ),
            hovertemplate=(
                "<b>%{customdata[0]} %{customdata[1]}</b><br>"
                "All Stars Off: %{customdata[2]:.1%}<br>"
                "Primary Star Off: %{customdata[3]:.1%}<br>"
                "Avg Stars On: %{customdata[4]:.2f}<extra></extra>"
            ),
        )
    )
    if y_col != "starOffPct":
        fig.add_trace(
            go.Scatter(
                x=tl["gameElapsedMin"],
                y=tl["starOffPct"],
                mode="lines",
                name="All Stars Off %",
                line=dict(color="#f97316", width=1.6, dash="dot"),
            )
        )

    for qw in rot_info["quarterWindows"]:
        q_offset = (qw["period"] - 1) * 12.0
        fig.add_vrect(
            x0=q_offset + qw["restStartElapsedMin"],
            x1=q_offset + qw["restEndElapsedMin"],
            fillcolor="rgba(34, 197, 94, 0.16)",
            line_width=0,
            annotation_text=f"Q{qw['period']} {qw['clockWindowStart']}–{qw['clockWindowEnd']}",
            annotation_position="top left",
        )
    for q_div in [12.0, 24.0, 36.0]:
        fig.add_vline(x=q_div, line_dash="dash", line_color="gray", opacity=0.5)

    fig.update_layout(
        height=330,
        margin=dict(l=10, r=10, t=35, b=10),
        xaxis=dict(
            title="Game Elapsed Minutes (Q1: 0–12 | Q2: 12–24 | Q3: 24–36 | Q4: 36–48)",
            tickvals=[0, 6, 12, 18, 24, 30, 36, 42, 48],
        ),
        yaxis=dict(title="Star-Resting Rate", tickformat=".0%", range=[0, 1.05]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig, use_container_width=True, key=f"{key_prefix}_rot_timeline_{team_tricode}")

    qw_df = pd.DataFrame(rot_info["quarterWindows"])
    if not qw_df.empty:
        qw_disp = qw_df[
            ["quarterLabel", "clockWindowStart", "clockWindowEnd", "windowAvgStarOffPct", "primaryWindowMetric", "qtrNonStarNetRatingGap"]
        ].copy()
        qw_disp.columns = ["Quarter", "Window Start", "Window End", "Avg Star-Off%", "Metric", "Qtr Non-Star NetRtg Gap"]
        st.dataframe(
            qw_disp.style.format({"Avg Star-Off%": "{:.1%}", "Qtr Non-Star NetRtg Gap": "{:+.1f}"}),
            use_container_width=True,
            hide_index=True,
        )
    return rot_info


def main() -> None:
    eng = load_all_engines()
    rec: EndGameRecommender = eng["rec"]
    meta_df: pd.DataFrame = eng["meta"]
    eval_summary: dict = eng["eval_summary"]
    advisor: SubstitutionAdvisor = eng["advisor"]
    profiles: pd.DataFrame = eng["profiles"]
    star_off: pd.DataFrame = eng["star_off"]
    p_fat_sum: pd.DataFrame = eng["p_fat_sum"]
    p_fat_curves: pd.DataFrame = eng["p_fat_curves"]
    h2h_pairs: pd.DataFrame = eng["h2h_pairs"]
    h2h_def_cards: pd.DataFrame = eng["h2h_def_cards"]
    h2h_off_cards: pd.DataFrame = eng["h2h_off_cards"]
    h2h_findings: dict = eng["h2h_findings"]
    gat_val: dict = eng["gat_val"]
    sub_bt: dict = eng["sub_bt"]
    clutch_ft_df: pd.DataFrame = eng["clutch_ft"]
    vuln_df: pd.DataFrame = eng["vuln_df"]
    rot_df: pd.DataFrame = eng["rot_df"]

    st.title("🏀 Gonzaga University — NBA Strategy & Substitution Workbench")
    st.caption(
        "**2027 USC Sports Data Analytics Competition Prep** | **3,976 NBA games (2023–26 + Dec 2026)** | "
        "**3.71M 1v1 matchup possessions** | **490 player fatigue curves** | **2,224 player-season biometric & speed profiles**."
    )

    with st.sidebar:
        st.header("⚙️ Model Assumptions & Weights")
        st.caption("Defaults are empirically calibrated via **96,868-stint WLS** & **535K-shot fixed effects**.")
        phil = st.selectbox(
            "Coaching Philosophy Preset",
            [
                "Data-Calibrated Optimal (Default)",
                "Fatigue & Tempo Heavy",
                "Length & Switch Defense",
                "Star-Hunting Offense",
            ],
            key="sub_phil_preset",
        )
        preset_w = {
            "Data-Calibrated Optimal (Default)": (0.77, 1.47, 1.00, 0.26, 2.60, 1.00),
            "Fatigue & Tempo Heavy": (0.65, 1.20, 1.65, 0.20, 2.60, 1.25),
            "Length & Switch Defense": (0.70, 1.20, 1.00, 0.55, 2.60, 1.00),
            "Star-Hunting Offense": (0.90, 2.40, 0.85, 0.22, 2.20, 0.90),
        }[phil]
        w_talent = st.slider("Talent / NetRtg Weight", 0.10, 1.50, float(preset_w[0]), 0.05, key="w_tal")
        w_star = st.slider("Star-Resting Attack Weight", 0.00, 3.50, float(preset_w[1]), 0.10, key="w_star")
        w_fat = st.slider("Hydration Sponsor Fatigue Relief Weight", 0.00, 2.50, float(preset_w[2]), 0.10, key="w_fat")
        w_len = st.slider("Physical Length Weight (per inch)", 0.00, 0.80, float(preset_w[3]), 0.02, key="w_len")
        w_foul = st.slider("Foul-Trouble Protection Weight", 0.00, 5.00, float(preset_w[4]), 0.20, key="w_foul")
        w_gsens = st.slider("Banister Drain Sensitivity", 0.50, 1.60, float(preset_w[5]), 0.05, key="w_gsens")
        w_rim_guard = st.slider("No-Rim-Protector Guardrail Penalty", 0.00, 5.00, 2.50, 0.25, key="w_rim_guard")
        w_space_guard = st.slider("Low-Spacing Guardrail Penalty (per shooter <3)", 0.00, 3.00, 1.25, 0.25, key="w_space_guard")
        active_weights = SubstitutionWeights(
            talent_weight=w_talent,
            star_attack_weight=w_star,
            fatigue_weight=w_fat,
            matchup_length_weight=w_len,
            foul_protect_weight=w_foul,
            gatorade_sensitivity=w_gsens,
            rim_guardrail_penalty=w_rim_guard,
            spacing_guardrail_penalty=w_space_guard,
        )

    tab_live, tab_p_fat, tab_h2h, tab_sub, tab_mm, tab_gat, tab_end, tab_pace, tab_rep = st.tabs([
        "🔴 Live Game Center",
        "🧬 Player Fatigue & Outliers",
        "⚔️ 1v1 Head-to-Head Size & Length",
        "🔄 Manual Substitution Sandbox",
        "📏 Physical Mismatch Scout",
        "⚡ Hydration Sponsor & Star-Off Aggregate",
        "🎯 End-Game Co-Pilot (Last 5:00)",
        "📊 Comeback & Pace Landscape",
        "🎬 2026–27 Replay & Validation",
    ])

    # ==================================================================
    # TAB 0: LIVE GAME CENTER (ROSTER-AWARE REAL-TIME RECOMMENDATIONS)
    # ==================================================================
    with tab_live:
        st.subheader("Live NBA Game Center — Roster-Aware Substitutions & End-Game Co-Pilot")
        st.markdown(
            "Select any **currently live**, **today's scheduled**, or **recent 2026–27 game** to pull real-time "
            "`ACTIVE` rosters, exact `oncourt` 5v5 lineups, personal fouls, live Hydration Sponsor scores, and tactical calls."
        )

        slate = fetch_live_slate(meta_df)
        if not slate:
            st.warning("Could not load NBA live scoreboard right now. Try refreshing or use the Manual Sandbox tabs.")
        else:
            lc1, lc2, lc3, lc4, lc5 = st.columns([2.0, 0.85, 0.75, 1.1, 0.55])
            game_opts = {g["label"]: g for g in slate}
            sel_game_lbl = lc1.selectbox("Select Live / Today / Recent 2026–27 Game", list(game_opts.keys()), key="live_game_sel")
            sel_g = game_opts[sel_game_lbl]
            coach_side = lc2.radio("Coach Perspective", ["Home", "Away"], horizontal=True, key="live_side")
            q_labels = ["Q1", "Q2", "Q3", "Q4", "OT1"]
            q_map = {"Q1": 1, "Q2": 2, "Q3": 3, "Q4": 4, "OT1": 5}
            default_q_idx = min(max(int(sel_g.get("period") or 4) - 1, 0), 4) if sel_g["gameStatus"] == 2 else 3
            sel_q_lbl = lc3.selectbox("Quarter", q_labels, index=default_q_idx, key="live_quarter")
            target_period = q_map[sel_q_lbl]
            max_q_sec = 300 if target_period >= 5 else 720
            clock_stops = list(range(max_q_sec, -1, -30))
            default_clk = 0 if sel_g["gameStatus"] == 2 else (120 if target_period >= 5 else 180)
            sel_clk_sec = lc4.select_slider(
                "Minute Left in Quarter",
                options=clock_stops,
                value=default_clk,
                format_func=lambda s: f"{int(s // 60)}:{int(s % 60):02d}",
                key=f"live_clk_{sel_q_lbl}",
            )
            if lc5.button("🔄 Refresh", key="live_refresh"):
                st.rerun()

            try:
                lst = fetch_live_game_state(
                    sel_g["gameId"],
                    target_period=target_period,
                    target_clock_sec=float(sel_clk_sec),
                )
                h_tri = lst["homeTricode"] or sel_g["homeTricode"]
                a_tri = lst["awayTricode"] or sel_g["awayTricode"]
                own_tri = h_tri if coach_side == "Home" else a_tri
                opp_tri = a_tri if coach_side == "Home" else h_tri
                own_score = lst["scoreHome"] if coach_side == "Home" else lst["scoreAway"]
                opp_score = lst["scoreAway"] if coach_side == "Home" else lst["scoreHome"]
                own_on = lst["homeOnIds"] if coach_side == "Home" else lst["awayOnIds"]
                opp_on = lst["awayOnIds"] if coach_side == "Home" else lst["homeOnIds"]
                own_active = lst["homeActiveIds"] if coach_side == "Home" else lst["awayActiveIds"]
                opp_active = lst["awayActiveIds"] if coach_side == "Home" else lst["homeActiveIds"]
                own_inactive = lst["homeInactive"] if coach_side == "Home" else lst["awayInactive"]
                opp_inactive = lst["awayInactive"] if coach_side == "Home" else lst["homeInactive"]
                last_opp_sub = lst["lastSubInAway"] if coach_side == "Home" else lst["lastSubInHome"]

                b1, b2, b3, b4, b5 = st.columns(5)
                b1.metric("Matchup", f"{a_tri} @ {h_tri}", lst["gameStatusText"] or f"Q{lst['period']}")
                b2.metric("Live Score", f"{a_tri} {lst['scoreAway']} – {h_tri} {lst['scoreHome']}", f"{own_tri} Margin: {own_score - opp_score:+d}")
                b3.metric("Period & Clock", f"Q{lst['period']} • {fmt_clock(lst['clockSec'])}", f"Actions: {lst['replayedActions']}/{lst['totalActions']}")
                b4.metric(f"{own_tri} Dressed Active", f"{len(own_active)} Active", f"{len(own_inactive)} Inactive/Out")
                b5.metric(f"{opp_tri} Dressed Active", f"{len(opp_active)} Active", f"{len(opp_inactive)} Inactive/Out")

                if lst["gameStatus"] == 1 and lst["totalActions"] == 0:
                    st.info(f"**{a_tri} @ {h_tri}** has not tipped off yet ({lst['gameStatusText']}). Showing pre-game **Same-Type Physical Mismatch Scout** below:")
                    mm_pre = advisor.find_physical_mismatch_targets("2026-27", own_tri, opp_tri, min_style_sim=0.52, min_height_adv=1.5)
                    if not mm_pre.empty:
                        st.dataframe(mm_pre[["ownPlayer", "ownHeight", "ownWingspanIn", "ownSpeed", "oppPlayer", "oppHeight", "oppWingspanIn", "oppSpeed", "styleSimilarity", "heightAdvIn", "wingspanAdvIn", "speedDiffMph"]].head(15), use_container_width=True, hide_index=True)
                else:
                    own_to_rem = int(lst.get("homeTimeoutsRemaining", 4) if coach_side == "Home" else lst.get("awayTimeoutsRemaining", 4))
                    opp_run = int(lst.get("awayRecentRun", 0) if coach_side == "Home" else lst.get("homeRecentRun", 0))
                    own_bench_ids = [int(pid) for pid in own_active if int(pid) not in set(own_on)]

                    if len(own_on) == 5 and len(opp_on) == 5:
                        live_sub = advisor.recommend_substitutions(
                            season_year="2026-27",
                            own_team=own_tri,
                            opp_team=opp_tri,
                            own_on_ids=own_on,
                            opp_on_ids=opp_on,
                            player_fatigue_state=lst["fatigueState"],
                            recent_opp_sub_in_id=last_opp_sub,
                            game_period=lst["period"],
                            clock_sec=lst["clockSec"],
                            score_margin=own_score - opp_score,
                            active_own_ids=own_active,
                            active_opp_ids=opp_active,
                            fouls_map=lst["foulsMap"],
                            weights=active_weights,
                        )
                        lctx = live_sub["context"]

                        # Step 2: Live Timeout Trigger ("Hydration Sponsor Free Stamina Reset")
                        to_trig = evaluate_timeout_trigger(
                            own_on_ids=own_on,
                            fatigue_state=lst["fatigueState"],
                            opp_scoring_run=opp_run,
                            margin=own_score - opp_score,
                            period=lst["period"],
                            clock_sec=lst["clockSec"],
                            timeouts_remaining=own_to_rem,
                            profiles_df=profiles,
                        )
                        if to_trig["shouldCallTimeout"]:
                            trig_msg = (
                                f"⏱️ **HYDRATION SPONSOR FREE STAMINA RESET ({to_trig['urgency']} TIMEOUT TRIGGER):** "
                                f"{to_trig['rationale']} "
                                f"(Avg Hydration Sponsor: **{to_trig['avgHydration']:.1f}** → **+{to_trig['estimatedHydrationGain']:.1f}** on timeout | "
                                f"Opp Run: **{to_trig['oppScoringRun']}-0** | TO Left: **{to_trig['timeoutsRemaining']}**)"
                            )
                            if to_trig["urgency"] == "HIGH":
                                st.error(trig_msg)
                            else:
                                st.warning(trig_msg)
                        else:
                            st.info(
                                f"💧 **Hydration Sponsor Timeout Monitor:** {to_trig['rationale']} "
                                f"(Avg Hydration: **{to_trig['avgHydration']:.1f}** | Opp Run: **{to_trig['oppScoringRun']}** | TO Left: **{to_trig['timeoutsRemaining']}**)"
                            )

                        # Step 2: Live "Attack Matchup Now" Banner
                        atk_alerts = detect_live_attack_alerts(
                            own_on_ids=own_on,
                            opp_on_ids=opp_on,
                            profiles_df=profiles,
                            h2h_defender_cards_df=h2h_def_cards,
                            own_bench_ids=own_bench_ids,
                            season_year="2026-27",
                        )
                        if atk_alerts:
                            top_atk = atk_alerts[0]
                            st.success(
                                f"⚔️ **{top_atk['headline']}** — {top_atk['reason']} "
                                f"(Est **{top_atk['expectedEfgBoost']:+.1%} eFG%** | **{top_atk['expectedPts100Boost']:+.1f} Pts/100**)"
                            )
                            if len(atk_alerts) > 1:
                                with st.expander(f"View all {len(atk_alerts)} Live Attack Matchup Alerts", expanded=False):
                                    atk_df = pd.DataFrame(atk_alerts)[
                                        ["attackerName", "attackerHeight", "attackerOnCourt", "defenderName", "defenderHeight", "heightDeltaIn", "expectedEfgBoost", "expectedPts100Boost", "reason"]
                                    ].copy()
                                    atk_df.columns = ["Attacker", "Ht", "On Court", "Vulnerable Defender", "Def Ht", "Ht Δ (in)", "Exp eFG% Boost", "Exp Pts/100 Boost", "Matchup Note"]
                                    st.dataframe(atk_df, use_container_width=True, hide_index=True)

                        # Step 3: Upcoming Opponent Star-Rest Pre-Staging Alert
                        try:
                            rest_alert = check_upcoming_star_rest_window(
                                rot_df,
                                opp_tri,
                                period=lst["period"],
                                clock_sec=lst["clockSec"],
                                lookahead_sec=120.0,
                                season_year="2026-27",
                            )
                            if rest_alert["alert"]:
                                st.warning(f"📅 **OPPONENT STAR-REST PRE-STAGING ALERT:** {rest_alert['alertMessage']}")
                        except ValueError:
                            pass

                        if lctx["isStarRestingWindow"]:
                            resting_s = ", ".join(lctx["oppStarsResting"]) if lctx["oppStarsResting"] else "Active Star(s)"
                            st.warning(f"🚨 **LIVE STAR-RESTING WINDOW:** {opp_tri} has **0 stars on court** (resting: **{resting_s}**). Opp On-Court NetRtg: **{lctx['oppAvgNet']:+.1f}** | Opp Min Hydration Sponsor: **{lctx['oppMinGatorade']:.0f}**.")

                        lc_l, lc_r = st.columns(2)
                        with lc_l:
                            st.markdown(f"**{own_tri} On-Court (Live Hydration Sponsor, Fouls & Balance: {lctx.get('ownRimProtectorsOn', 0)} Rim | {lctx.get('ownShootersOn', 0)} 3PT)**")
                            loo = live_sub["ownOnCourt"].copy()
                            loo["Hydration Sponsor"] = loo["gatoradeScore"].map(gatorade_badge)
                            loo["Ht"] = loo["heightInches"].map(format_height)
                            st.dataframe(loo[["playerName", "archetype", "isStar", "Hydration Sponsor", "contMin", "cumMin", "fouls", "Ht", "wingspanInches", "avgSpeed"]], use_container_width=True, hide_index=True)
                        with lc_r:
                            st.markdown(f"**{opp_tri} On-Court (Live Hydration Sponsor & Fouls)**")
                            lpo = live_sub["oppOnCourt"].copy()
                            lpo["Hydration Sponsor"] = lpo["gatoradeScore"].map(gatorade_badge)
                            lpo["Ht"] = lpo["heightInches"].map(format_height)
                            st.dataframe(lpo[["playerName", "archetype", "isStar", "Hydration Sponsor", "contMin", "cumMin", "fouls", "Ht", "wingspanInches", "avgSpeed"]], use_container_width=True, hide_index=True)

                        st.markdown("### 🔄 Live Roster-Aware Substitution Recommendations (Active Bench Only)")
                        l_top = live_sub["topSubInRecommendations"].copy()
                        if not l_top.empty:
                            l_top["Guardrails"] = l_top.apply(format_guardrail_badge, axis=1)
                            disp_lt = l_top[["subIn", "subInGatorade", "subOut", "subOutGatorade", "estNetSwing100", "Guardrails", "talentDiff", "gatoradeDiff", "matchupBonus", "rationale"]].head(8).copy()
                            disp_lt.columns = ["Sub In (Active)", "In Hydration", "Sub Out", "Out Hydration", "Est Net Swing/100", "Lineup Guardrails", "Talent Δ", "Hydration Δ", "Matchup Bonus", "Live Rationale"]
                            st.dataframe(disp_lt, use_container_width=True, hide_index=True)

                        with st.expander("Inactive / Out Players Filtered From Recommendations", expanded=False):
                            in_c1, in_c2 = st.columns(2)
                            in_c1.write(f"**{own_tri} Out:**", [f"{x['name']} ({x['reason']})" for x in own_inactive] or ["None"])
                            in_c2.write(f"**{opp_tri} Out:**", [f"{x['name']} ({x['reason']})" for x in opp_inactive] or ["None"])
                    else:
                        st.info(f"Waiting for 5v5 lineup lock ({len(own_on)} vs {len(opp_on)} players detected at this timestamp).")

                    # Automatically trigger Last-5:00 End-Game Pace & WP Co-Pilot when Q4 <= 5:00 or OT
                    if (lst["period"] == 4 and lst["clockSec"] <= 300.0) or lst["period"] >= 5:
                        st.markdown("---")
                        st.markdown("### 🎯 Live Last-5:00 End-Game Pace, Foul & Scouting Co-Pilot (Active!)")
                        poss_is_home = lst["possessionTeamId"] == lst["homeTeamId"]
                        off_is_home = poss_is_home if lst["possessionTeamId"] in (lst["homeTeamId"], lst["awayTeamId"]) else (coach_side == "Home")
                        off_tri_eg = h_tri if off_is_home else a_tri
                        m_eg = (lst["scoreHome"] - lst["scoreAway"]) if off_is_home else (lst["scoreAway"] - lst["scoreHome"])
                        eg_res = rec.evaluate_strategies(
                            start_clock=max(2.0, lst["clockSec"]),
                            margin_off=m_eg,
                            is_ot=int(lst["period"] >= 5),
                            is_home_off=int(off_is_home),
                            def_in_bonus=lst["homeInBonus"] if off_is_home else lst["awayInBonus"],
                            off_timeouts_used=lst["homeTimeoutsUsed"] if off_is_home else lst["awayTimeoutsUsed"],
                            def_timeouts_used=lst["awayTimeoutsUsed"] if off_is_home else lst["homeTimeoutsUsed"],
                            off_pre_ortg=lst["homePreORtg"] if off_is_home else lst["awayPreORtg"],
                            def_pre_ortg=lst["awayPreORtg"] if off_is_home else lst["homePreORtg"],
                            off_pre_sec=lst["homePreSec"] if off_is_home else lst["awayPreSec"],
                            def_pre_sec=lst["awayPreSec"] if off_is_home else lst["homePreSec"],
                            top_k=80,
                        )
                        top_eg = eg_res["top_recommendation"]
                        if top_eg:
                            st.success(
                                f"**Ball with {off_tri_eg} ({eg_res['role']}, Margin {m_eg:+d} @ {fmt_clock(lst['clockSec'])})** • "
                                f"Model WP: **{eg_res['model_wp']:.1%}** | Similar Games (n={eg_res['similar_n']}): **{eg_res['similar_win_rate']:.1%}** → "
                                f"Recommended: **{top_eg['strategy']}** (~{top_eg['expectedSec']:.1f}s, {top_eg['expectedPPP']:.2f} PPP, **ΔWP {top_eg['expectedWPDelta']:+.2%}**)"
                            )

                        # Step 1 Live Foul Targetability & Intentional Foul / Foul-Up-3 Signals
                        if opp_on:
                            ft_live = rank_foul_targets_and_inbounders(
                                clutch_ft_df,
                                opp_on_ids=opp_on,
                                own_bench_ids=own_bench_ids,
                                season_year="2026-27",
                                own_on_ids=own_on,
                            )
                            own_margin = own_score - opp_score
                            opp_in_bon = bool(lst["awayInBonus"] if coach_side == "Home" else lst["homeInBonus"])
                            opp_to_rem_eg = int(lst.get("awayTimeoutsRemaining", 1) if coach_side == "Home" else lst.get("homeTimeoutsRemaining", 1))
                            opp_ft_list = ft_live["foulTargets"]["shrunkClutchFtPct"].tolist() if not ft_live["foulTargets"].empty else [0.78]

                            eg_c1, eg_c2 = st.columns(2)
                            with eg_c1:
                                best_t = ft_live.get("bestFoulTarget") or {}
                                best_in = ft_live.get("bestInbounder") or {}
                                if best_t:
                                    st.info(
                                        f"🎯 **Top Foul Target ({opp_tri}):** **{best_t['playerName']}** "
                                        f"(Shrunk Clutch FT%: **{best_t['shrunkClutchFtPct']:.1%}**, Targetability: **{best_t['targetabilityScore']:.0f}/100**) | "
                                        f"🛡️ **Safest Bench Inbounder ({own_tri}):** **{best_in.get('playerName', 'N/A')}** "
                                        f"({best_in.get('shrunkClutchFtPct', 0.0):.1%} FT)"
                                    )
                                if own_margin < 0 and lst["clockSec"] <= 60.0:
                                    tr_call = evaluate_trailing_foul_strategy(
                                        recommender=rec,
                                        seconds_remaining=max(2.0, lst["clockSec"]),
                                        margin=own_margin,
                                        opp_in_bonus=opp_in_bon,
                                        timeouts_left=own_to_rem,
                                        opp_timeouts_left=opp_to_rem_eg,
                                        opp_on_ft_pct=opp_ft_list,
                                        is_home_trailing=int(coach_side == "Home"),
                                        is_ot=int(lst["period"] >= 5),
                                        include_boundary_analysis=False,
                                    )
                                    st.warning(f"📣 **Trailing Foul Call ({own_margin:+d} @ {fmt_clock(lst['clockSec'])}):** `{tr_call['recommendation']}` — {tr_call['reason']}")
                                elif own_margin == 3 and lst["clockSec"] <= 24.0:
                                    own_ft_mean = float(ft_live["ownOnCourtFtSummary"]["shrunkClutchFtPct"].mean()) if not ft_live["ownOnCourtFtSummary"].empty else 0.80
                                    up3_call = evaluate_foul_up_3(
                                        recommender=rec,
                                        seconds_remaining=max(1.0, lst["clockSec"]),
                                        opp_ft_pct=float(np.mean(opp_ft_list)),
                                        own_ft_pct=own_ft_mean,
                                        opp_timeouts_left=opp_to_rem_eg,
                                        own_timeouts_left=own_to_rem,
                                        is_home_leading=int(coach_side == "Home"),
                                        is_ot=int(lst["period"] >= 5),
                                    )
                                    st.warning(f"📣 **Up-3 Foul Call (@ {fmt_clock(lst['clockSec'])}):** `{up3_call['recommendation']}` — {up3_call['reason']}")
                            with eg_c2:
                                try:
                                    opp_card_live = get_team_vulnerability_card(vuln_df, opp_tri, season_year="ALL")
                                    st.info(
                                        f"🕵️ **{opp_tri} Late-Game Vulnerability ({opp_card_live['vulnerabilityTier']}, {opp_card_live['vulnerabilityScore']:.1f}/100):** "
                                        f"`{opp_card_live['primaryAttackTactic']}` • Late TOV {opp_card_live['lateTovRate']:.1%} | "
                                        f"Opp 3P% Allowed {opp_card_live['oppLate3pPctAllowed']:.1%} | Lead-Blown {opp_card_live['shrunkLeadBlownRate']:.1%}"
                                    )
                                except ValueError:
                                    pass
            except Exception as exc:
                st.error(f"Live feed temporarily unavailable for {sel_g['gameId']}: {exc}")

    # ==================================================================
    # TAB 1: PLAYER-SPECIFIC FATIGUE CURVES & OUTLIERS
    # ==================================================================
    with tab_p_fat:
        st.subheader("Player-Specific Time-Played Fatigue Curves & Stamina Outliers (2023–26)")
        st.markdown(
            "Inspect **individual player** shooting, rim-drive willingness, 3PT jumper drift, and Net Rating across "
            "continuous minutes played, cumulative game minutes, and Hydration Sponsor Readiness tiers."
        )

        qual_pool = p_fat_sum[p_fat_sum["qualifiedOutlierPool"]].copy()
        pf_c1, pf_c2, pf_c3 = st.columns([1.4, 1.0, 1.0])
        p_opts = {
            f"{r['playerName']} ({r['teamTricode']}, {r['fatigueOutlierType']}) — {int(r['totalFGA'])} FGA": int(r["playerId"])
            for _, r in p_fat_sum.iterrows()
        }
        sel_p_label = pf_c1.selectbox("Select Player to Inspect Individual Curve", list(p_opts.keys()), index=0, key="pf_sel_p")
        sel_pid = p_opts[sel_p_label]
        curve_choice = pf_c2.radio(
            "X-Axis Time Metric",
            ["continuous_min", "cumulative_min", "gatorade_tier"],
            format_func=lambda x: {
                "continuous_min": "Continuous Minutes",
                "cumulative_min": "Cumulative Minutes",
                "gatorade_tier": "Hydration Sponsor Tier",
            }[x],
            horizontal=True,
            key="pf_curve_type",
        )
        outlier_filter = pf_c3.selectbox(
            "Filter Outlier Leaderboard",
            ["All Qualified (≥450 FGA)", "Heavy-Fade Outlier (Sub Early)", "Ironman Outlier (Thrives Late)", "Bench-Bounce Outlier (Needs 6m+ Rest)", "Jumper-Drift Outlier (Stops Driving)"],
            key="pf_out_filter",
        )

        p_row = p_fat_sum[p_fat_sum["playerId"] == sel_pid].iloc[0]
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Outlier Classification", p_row["fatigueOutlierType"].split(" (")[0], f"Rec Max Stint: {p_row['recMaxContMin']:.0f} min")
        m2.metric("Base eFG%", f"{p_row['baseEFG']:.1%}", f"{int(p_row['totalFGA'])} non-garbage FGA")
        fv_t = p_row["tiredVsFreshEFG"]
        m3.metric("Fatigued (<60) vs Fresh (≥80)", f"{fv_t:+.1%}" if pd.notna(fv_t) else "N/A", f"Tired FGA: {int(p_row['tiredFGA'])}")
        bb_v = p_row["benchBounceEFG"]
        m4.metric("Bench Bounce (6m+ Rest)", f"{bb_v:+.1%}" if pd.notna(bb_v) else "N/A", "After ≥16m game load")
        nd_v = p_row["tiredVsFreshNet100"]
        m5.metric("NetRtg Δ (Tired vs Fresh)", f"{nd_v:+.1f}" if pd.notna(nd_v) else "N/A", "Per 100 poss")

        pc_sub = p_fat_curves[(p_fat_curves["playerId"] == sel_pid) & (p_fat_curves["curveType"] == curve_choice)].copy()
        pc1, pc2 = st.columns(2)
        with pc1:
            if not pc_sub.empty:
                fig_pc = go.Figure()
                fig_pc.add_trace(go.Bar(x=pc_sub["bucket"], y=pc_sub["efg"], name="eFG%", text=pc_sub["efg"].map(lambda v: f"{v:.1%}")))
                fig_pc.add_hline(y=float(p_row["baseEFG"]), line_dash="dash", line_color="orange", annotation_text="Player Avg eFG%")
                fig_pc.update_layout(title=f"{p_row['playerName']}: eFG% by {curve_choice}", yaxis_tickformat=".1%", height=350)
                st.plotly_chart(fig_pc, use_container_width=True)
        with pc2:
            if not pc_sub.empty:
                fig_sr = go.Figure()
                fig_sr.add_trace(go.Scatter(x=pc_sub["bucket"], y=pc_sub["threeShare"], mode="lines+markers", name="3PA Share"))
                fig_sr.add_trace(go.Scatter(x=pc_sub["bucket"], y=pc_sub["rimShare"], mode="lines+markers", name="Rim Attempt Share"))
                fig_sr.update_layout(title=f"{p_row['playerName']}: Shot Selection Shift (3PT vs Rim)", yaxis_tickformat=".0%", height=350)
                st.plotly_chart(fig_sr, use_container_width=True)

        st.markdown("### Individual Fatigue Outliers Across Qualified NBA Rotation Players")
        fig_out = px.scatter(
            qual_pool,
            x="freshEFG",
            y="tiredEFG",
            color="fatigueOutlierType",
            size="tiredFGA",
            hover_data=["playerName", "teamTricode", "age", "tiredVsFreshEFG", "tiredRimDelta", "tired3PADelta", "benchBounceEFG", "recMaxContMin"],
            title="Fresh eFG% (Hydration Sponsor ≥ 80) vs. Fatigued eFG% (Hydration Sponsor < 60) — Below Diagonal = Fatigue Fade",
            labels={"freshEFG": "Fresh eFG% (Hydration Sponsor 80–100)", "tiredEFG": "Fatigued eFG% (Hydration Sponsor < 60)"},
        )
        fig_out.add_trace(go.Scatter(x=[0.40, 0.70], y=[0.40, 0.70], mode="lines", line=dict(dash="dash", color="gray"), name="Zero Decay Line"))
        fig_out.update_xaxes(tickformat=".0%")
        fig_out.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig_out, use_container_width=True)

        tbl_pool = qual_pool if outlier_filter == "All Qualified (≥450 FGA)" else qual_pool[qual_pool["fatigueOutlierType"] == outlier_filter]
        sort_asc = "Heavy-Fade" in outlier_filter
        tbl_disp = tbl_pool.sort_values("shrunkTiredVsFreshEFG", ascending=sort_asc)[
            ["playerName", "teamTricode", "age", "fatigueOutlierType", "totalFGA", "freshFGA", "tiredFGA", "freshEFG", "tiredEFG", "tiredVsFreshEFG", "shrunkTiredVsFreshEFG", "tiredVsFreshZ", "tiredRimDelta", "tired3PADelta", "shrunkBenchBounceEFG", "tiredVsFreshNet100", "recMaxContMin"]
        ].head(25)
        st.dataframe(
            tbl_disp.style.format({
                "freshEFG": "{:.1%}",
                "tiredEFG": "{:.1%}",
                "tiredVsFreshEFG": "{:+.1%}",
                "shrunkTiredVsFreshEFG": "{:+.1%}",
                "tiredVsFreshZ": "{:+.2f}",
                "tiredRimDelta": "{:+.1%}",
                "tired3PADelta": "{:+.1%}",
                "shrunkBenchBounceEFG": "{:+.1%}",
                "tiredVsFreshNet100": "{:+.1f}",
                "recMaxContMin": "{:.0f}m",
            }),
            use_container_width=True,
            hide_index=True,
        )

    # ==================================================================
    # TAB 2: 1v1 HEAD-TO-HEAD SIZE, WINGSPAN & SPEED MATCHUPS
    # ==================================================================
    with tab_h2h:
        st.subheader("1v1 Head-to-Head Size, Wingspan & Speed Impact (3.71M Matchup Possessions)")
        st.markdown(
            "Direct **player-vs-player** NBA tracking matchups (controlling for each offensive scorer's baseline efficiency)—not team averages."
        )

        st_1v1 = pd.DataFrame(h2h_findings["same_type_length_speed_1v1"])
        h_1v1 = pd.DataFrame(h2h_findings["height_1v1_outcomes"])
        w_1v1 = pd.DataFrame(h2h_findings["wingspan_1v1_outcomes"])

        c_h1, c_h2 = st.columns(2)
        with c_h1:
            fig_st1 = px.bar(
                st_1v1,
                x="bucket",
                y="pts100VsOffBase",
                color="bucket",
                text=st_1v1["pts100VsOffBase"].map(lambda v: f"{v:+.2f}"),
                title="Same-Type 1v1: Points/100 Allowed vs. Offender Baseline",
                labels={"bucket": "", "pts100VsOffBase": "Pts/100 vs Offender Baseline"},
            )
            fig_st1.update_layout(showlegend=False, height=360)
            st.plotly_chart(fig_st1, use_container_width=True)
            st.dataframe(st_1v1[["bucket", "partialPoss", "ptsPer100Poss", "pts100VsOffBase", "efgPct", "foulsPer100", "blkPerFGA"]], use_container_width=True, hide_index=True)

        with c_h2:
            dim_choice = st.radio("Inspect 1v1 Differential", ["Height Differential (Def - Off)", "Wingspan Differential (Def - Off)"], horizontal=True, key="h2h_dim")
            dim_df = h_1v1 if "Height" in dim_choice else w_1v1
            fig_hw = px.bar(
                dim_df,
                x="bucket",
                y="ptsPer100Poss",
                text=dim_df["ptsPer100Poss"].map(lambda v: f"{v:.1f}"),
                title=f"1v1 Points/100 Matchup Possession by {dim_choice}",
                labels={"bucket": "", "ptsPer100Poss": "Pts / 100 Matchup Poss"},
            )
            fig_hw.update_layout(height=360)
            st.plotly_chart(fig_hw, use_container_width=True)
            st.dataframe(dim_df[["bucket", "partialPoss", "ptsPer100Poss", "pts100VsOffBase", "efgPct", "efgVsOffBase", "blkPerFGA", "foulsPer100"]], use_container_width=True, hide_index=True)

        st.markdown("### Interactive 1v1 Head-to-Head Matchup Lookup (2023–26 Career Pairs)")
        hl1, hl2, hl3 = st.columns([1.0, 1.2, 1.0])
        mode_1v1 = hl1.radio("Lookup Focus", ["By Defender (Who Do They Shut Down / Struggle Vs?)", "By Offensive Scorer (Who Can't Guard Them?)"], key="h2h_mode")
        if "Defender" in mode_1v1:
            names_list = sorted(h2h_pairs["def_playerName"].dropna().unique().tolist())
            def_idx = names_list.index("Luguentz Dort") if "Luguentz Dort" in names_list else 0
            sel_name = hl2.selectbox("Select Defender", names_list, index=def_idx, key="h2h_p_sel")
            min_poss_1v1 = hl3.slider("Min Matchup Partial Poss", 15, 150, 35, step=5, key="h2h_min_poss")
            sub_1v1 = h2h_pairs[(h2h_pairs["def_playerName"] == sel_name) & (h2h_pairs["partialPoss"] >= min_poss_1v1)].copy()
            sub_1v1 = sub_1v1.sort_values("partialPoss", ascending=False)
            cols_show = ["off_playerName", "off_teamTricode", "defHeightAdvIn", "defWingspanAdvIn", "defSpeedAdvMph", "partialPoss", "offPts", "ptsPer100Poss", "fgm", "fga", "efgPct", "blk", "tov", "shootingFouls"]
            rename_map = {"off_playerName": "Offender Guarded", "off_teamTricode": "Team", "defHeightAdvIn": "Def Ht Edge", "defWingspanAdvIn": "Def WS Edge", "defSpeedAdvMph": "Def Spd Edge", "partialPoss": "Poss", "offPts": "Pts Allowed", "ptsPer100Poss": "Pts/100", "fgm": "FGM", "fga": "FGA", "efgPct": "eFG%", "blk": "BLK", "tov": "TOV", "shootingFouls": "Fouls"}
        else:
            names_list = sorted(h2h_pairs["off_playerName"].dropna().unique().tolist())
            def_idx = names_list.index("Shai Gilgeous-Alexander") if "Shai Gilgeous-Alexander" in names_list else 0
            sel_name = hl2.selectbox("Select Offensive Scorer", names_list, index=def_idx, key="h2h_p_sel")
            min_poss_1v1 = hl3.slider("Min Matchup Partial Poss", 15, 150, 35, step=5, key="h2h_min_poss")
            sub_1v1 = h2h_pairs[(h2h_pairs["off_playerName"] == sel_name) & (h2h_pairs["partialPoss"] >= min_poss_1v1)].copy()
            sub_1v1 = sub_1v1.sort_values("ptsPer100Poss", ascending=False)
            cols_show = ["def_playerName", "def_teamTricode", "defHeightAdvIn", "defWingspanAdvIn", "defSpeedAdvMph", "partialPoss", "offPts", "ptsPer100Poss", "fgm", "fga", "efgPct", "blk", "tov", "shootingFouls"]
            rename_map = {"def_playerName": "Primary Defender", "def_teamTricode": "Team", "defHeightAdvIn": "Def Ht Edge", "defWingspanAdvIn": "Def WS Edge", "defSpeedAdvMph": "Def Spd Edge", "partialPoss": "Poss", "offPts": "Pts Scored", "ptsPer100Poss": "Pts/100", "fgm": "FGM", "fga": "FGA", "efgPct": "eFG%", "blk": "BLK", "tov": "TOV", "shootingFouls": "Fouls"}

        if not sub_1v1.empty:
            disp_1v1 = sub_1v1[cols_show].head(30).rename(columns=rename_map)
            st.dataframe(
                disp_1v1.style.format({"Def Ht Edge": "{:+.1f}\"", "Def WS Edge": "{:+.1f}\"", "Def Spd Edge": "{:+.2f}", "Poss": "{:.0f}", "Pts/100": "{:.1f}", "eFG%": "{:.1%}"}),
                use_container_width=True,
                hide_index=True,
            )

        o1, o2, o3 = st.columns(3)
        with o1:
            st.markdown("**Perimeter Defenders Cooked by Taller Scorers (≤6'7\")**")
            st.dataframe(pd.DataFrame(h2h_findings["perimeter_defenders_vulnerable_to_taller"])[["playerName", "heightFmt", "wingspanInches", "vsTallerEfgDelta", "vsTallerPts100Delta"]].head(10), use_container_width=True, hide_index=True)
        with o2:
            st.markdown("**1v1 Length-Lockdown Defenders (6'4\"+)**")
            st.dataframe(pd.DataFrame(h2h_findings["length_lockdown_defenders"])[["playerName", "heightFmt", "wingspanInches", "avgSpeed", "defEfgVsOffBase", "defPts100VsOffBase"]].head(10), use_container_width=True, hide_index=True)
        with o3:
            st.markdown("**Scorers Who Punish Shorter Defenders**")
            st.dataframe(pd.DataFrame(h2h_findings["offenders_hunting_shorter_defs"])[["playerName", "heightFmt", "efgVsShortDef", "efgVsTallDef", "sizeMismatchEfgBoost"]].head(10), use_container_width=True, hide_index=True)

    # ==================================================================
    # TAB 1: LIVE SUBSTITUTION & MATCHUP ADVISOR (FULL GAME)
    # ==================================================================
    with tab_sub:
        st.subheader("Full-Game Substitution & Opponent Vulnerability Advisor")
        st.markdown(
            "Detects **opponent star-resting windows**, **Hydration Sponsor fatigue gaps**, and **same-type physical upgrades** "
            "at any point in Q1–Q4 or OT."
        )
        c_top1, c_top2, c_top3, c_top4 = st.columns(4)
        season_sel = c_top1.selectbox("Roster Season", ["2026-27", "2025-26"], index=0, key="sub_season")
        teams_avail = sorted(profiles[profiles["seasonYear"] == season_sel]["teamTricode"].dropna().unique().tolist())
        def_own = teams_avail.index("OKC") if "OKC" in teams_avail else 0
        def_opp = teams_avail.index("BOS") if "BOS" in teams_avail else min(1, len(teams_avail) - 1)
        own_team = c_top2.selectbox("Your Team", teams_avail, index=def_own, key="sub_own_team")
        opp_team = c_top3.selectbox("Opponent Team", teams_avail, index=def_opp, key="sub_opp_team")
        sub_period = c_top4.selectbox("Quarter / Period", [1, 2, 3, 4], index=1, key="sub_per")

        own_roster = advisor.get_team_roster(season_sel, own_team, rotation_only=True)
        opp_roster = advisor.get_team_roster(season_sel, opp_team, rotation_only=True)

        own_name_map = {int(r["playerId"]): f"{r['playerName']} ({format_height(r['heightInches'])}, {r['archetype']})" for _, r in own_roster.iterrows()}
        opp_name_map = {int(r["playerId"]): f"{r['playerName']} ({format_height(r['heightInches'])}, {r['archetype']})" for _, r in opp_roster.iterrows()}

        c_pre1, c_pre2 = st.columns(2)
        with c_pre1:
            opp_preset = st.radio(
                "Opponent Lineup Scenario",
                ["Opponent Resting Stars (2nd Unit)", "Opponent Full Starters"],
                horizontal=True,
                key="opp_lineup_preset",
            )
            if opp_preset == "Opponent Resting Stars (2nd Unit)" and len(opp_roster[~opp_roster["isStar"]]) >= 5:
                default_opp_ids = opp_roster[~opp_roster["isStar"]]["playerId"].head(5).astype(int).tolist()
            else:
                default_opp_ids = opp_roster["playerId"].head(5).astype(int).tolist()

            opp_on_ids = st.multiselect(
                f"{opp_team} 5 On Court",
                options=list(opp_name_map.keys()),
                default=default_opp_ids[:5],
                format_func=lambda pid: opp_name_map.get(pid, str(pid)),
                max_selections=5,
                key="opp_on_sel",
            )
            recent_sub_opts = [None] + opp_on_ids
            recent_sub_in = st.selectbox(
                "Opponent Just Subbed In (Optional Matchup Focus)",
                options=recent_sub_opts,
                format_func=lambda pid: "None" if pid is None else opp_name_map.get(pid, str(pid)),
                key="opp_recent_sub",
            )

        with c_pre2:
            own_default = own_roster["playerId"].iloc[[1, 3, 4, 5, 6]].astype(int).tolist() if len(own_roster) >= 7 else own_roster["playerId"].head(5).astype(int).tolist()
            own_on_ids = st.multiselect(
                f"{own_team} 5 On Court",
                options=list(own_name_map.keys()),
                default=own_default,
                format_func=lambda pid: own_name_map.get(pid, str(pid)),
                max_selections=5,
                key="own_on_sel",
            )
            fatigue_preset = st.radio(
                "Fatigue State Preset",
                ["2 Own Players Fatigued (9m+ Stint)", "Fresh Start / Early Quarter", "Late-Game Heavy Load (30m+)"],
                horizontal=True,
                key="fat_preset",
            )

        # Build fatigue state map from preset
        fat_state = {}
        for idx_o, pid in enumerate(own_on_ids):
            if fatigue_preset == "2 Own Players Fatigued (9m+ Stint)":
                if idx_o in (0, 2):
                    fat_state[pid] = {"contSec": 570.0, "cumSec": 1560.0, "recentBenchSec": 0.0}
                else:
                    fat_state[pid] = {"contSec": 210.0, "cumSec": 900.0, "recentBenchSec": 0.0}
            elif fatigue_preset == "Late-Game Heavy Load (30m+)":
                fat_state[pid] = {"contSec": 480.0 if idx_o < 3 else 180.0, "cumSec": 1950.0 if idx_o < 3 else 1200.0, "recentBenchSec": 0.0}
            else:
                fat_state[pid] = {"contSec": 120.0, "cumSec": 360.0, "recentBenchSec": 0.0}

        for idx_p, pid in enumerate(opp_on_ids):
            if fatigue_preset == "Late-Game Heavy Load (30m+)":
                fat_state[pid] = {"contSec": 510.0 if idx_p < 3 else 180.0, "cumSec": 1900.0 if idx_p < 3 else 1100.0, "recentBenchSec": 0.0}
            elif idx_p == 0:
                fat_state[pid] = {"contSec": 520.0, "cumSec": 1440.0, "recentBenchSec": 0.0}
            else:
                fat_state[pid] = {"contSec": 240.0, "cumSec": 720.0, "recentBenchSec": 0.0}

        if len(own_on_ids) == 5 and len(opp_on_ids) == 5:
            rec_sub = advisor.recommend_substitutions(
                season_year=season_sel,
                own_team=own_team,
                opp_team=opp_team,
                own_on_ids=own_on_ids,
                opp_on_ids=opp_on_ids,
                player_fatigue_state=fat_state,
                recent_opp_sub_in_id=recent_sub_in,
                game_period=sub_period,
                weights=active_weights,
            )
            ctx = rec_sub["context"]

            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric(
                "Opponent Stars on Court",
                f"{ctx['oppStarsOn']} Stars",
                "🚨 STAR-RESTING WINDOW" if ctx["isStarRestingWindow"] else "Stars Active",
            )
            k2.metric(f"{opp_team} On-Court Avg NetRtg", f"{ctx['oppAvgNet']:+.1f}", f"Min Hydration Sponsor: {ctx['oppMinGatorade']:.0f}")
            k3.metric(f"{own_team} On-Court Avg Hydration Sponsor", f"{ctx['ownAvgGatorade']:.1f}", f"vs Opp {ctx['oppAvgGatorade']:.1f}")
            k4.metric(
                f"{own_team} Spacing & Rim Balance",
                f"{ctx.get('ownRimProtectorsOn', 0)} Rim | {ctx.get('ownShootersOn', 0)} 3PT",
                "✅ Balanced" if (ctx.get("ownRimProtectorsOn", 0) >= 1 and ctx.get("ownShootersOn", 0) >= 3) else "⚠️ Check Guardrails",
            )
            top_swaps = rec_sub["topSubInRecommendations"].copy()
            if not top_swaps.empty:
                best_sw = top_swaps.iloc[0]
                k5.metric("Top Bench Sub-In", best_sw["subIn"], f"Est {best_sw['estNetSwing100']:+.2f} Net/100")

            if ctx["isStarRestingWindow"]:
                resting_names = ", ".join(ctx["oppStarsResting"]) if ctx["oppStarsResting"] else "Primary stars"
                st.warning(
                    f"**Star-Resting Opportunity:** {opp_team} is resting **{resting_names}**. "
                    f"Backtested NBA data (110,189 poss) shows teams with stars on vs. opponent stars resting average **+4.72 Net Rating** (+3.61 lift)."
                )

            col_s1, col_s2 = st.columns(2)
            with col_s1:
                st.markdown(f"**{own_team} On-Court Hydration Sponsor & Matchup Status**")
                oo = rec_sub["ownOnCourt"].copy()
                oo["Hydration Sponsor"] = oo["gatoradeScore"].map(gatorade_badge)
                oo["Ht"] = oo["heightInches"].map(format_height)
                st.dataframe(
                    oo[["playerName", "archetype", "isStar", "Hydration Sponsor", "contMin", "cumMin", "Ht", "wingspanInches", "avgSpeed", "netRating"]],
                    use_container_width=True,
                    hide_index=True,
                )
            with col_s2:
                st.markdown(f"**{opp_team} On-Court Vulnerability & Hydration Sponsor Status**")
                po_df = rec_sub["oppOnCourt"].copy()
                po_df["Hydration Sponsor"] = po_df["gatoradeScore"].map(gatorade_badge)
                po_df["Ht"] = po_df["heightInches"].map(format_height)
                st.dataframe(
                    po_df[["playerName", "archetype", "isStar", "Hydration Sponsor", "contMin", "cumMin", "Ht", "wingspanInches", "avgSpeed", "netRating"]],
                    use_container_width=True,
                    hide_index=True,
                )

            st.subheader("Top Recommended Bench Substitutions (Lineup Guardrails Enforced)")
            top_swaps["Guardrails"] = top_swaps.apply(format_guardrail_badge, axis=1)
            disp_sw = top_swaps[
                ["subIn", "subInGatorade", "subOut", "subOutGatorade", "rawNetSwing100", "guardrailPenalty", "estNetSwing100", "rimProtectorsAfter", "shootersAfter", "Guardrails", "talentDiff", "gatoradeDiff", "matchupBonus", "starAttackBonus", "rationale"]
            ].head(8).copy()
            disp_sw.columns = [
                "Sub In", "In Hydration", "Sub Out", "Out Hydration", "Raw Net/100", "Guardrail Pen", "Est Net Swing/100",
                "Rim After", "3PT After", "Lineup Guardrail Status", "Talent Δ", "Hydration Δ", "Matchup Bonus", "Star-Attack", "Tactical Rationale",
            ]
            st.dataframe(disp_sw, use_container_width=True, hide_index=True)

            # Step 3: Opponent Star-Resting Rotation Timing Chart & Pre-Stage Check
            st.markdown("---")
            try:
                render_opponent_rotation_timeline(rot_df, opp_team, season_year=season_sel, key_prefix="sub")
                q_chk_clk = st.slider(f"Simulated Q{sub_period} Clock (sec) for Pre-Stage Alert", 0.0, 720.0, 480.0, 15.0, key="sub_rot_clk")
                pre_chk = check_upcoming_star_rest_window(rot_df, opp_team, period=sub_period, clock_sec=q_chk_clk, lookahead_sec=120.0, season_year=season_sel)
                if pre_chk["alert"]:
                    st.warning(f"📅 {pre_chk['alertMessage']}")
                else:
                    st.info(f"📅 {pre_chk['alertMessage']}")
            except ValueError:
                pass
        else:
            st.info("Select 5 players for both teams to compute live substitution recommendations.")

    # ==================================================================
    # TAB 2: PHYSICAL & STYLE MISMATCH SCOUT
    # ==================================================================
    with tab_mm:
        st.subheader("Same-Type Physical Upgrade Scout (Taller / Longer Wingspan, Not Slower)")
        m1, m2, m3, m4, m5 = st.columns(5)
        mm_season = m1.selectbox("Season", ["2026-27", "2025-26"], index=0, key="mm_season")
        mm_teams = sorted(profiles[profiles["seasonYear"] == mm_season]["teamTricode"].dropna().unique().tolist())
        mm_own = m2.selectbox("Your Team", mm_teams, index=mm_teams.index("OKC") if "OKC" in mm_teams else 0, key="mm_own")
        mm_opp = m3.selectbox("Opponent", mm_teams, index=mm_teams.index("BOS") if "BOS" in mm_teams else min(1, len(mm_teams) - 1), key="mm_opp")
        min_sim = m4.slider("Min Style Similarity", 0.45, 0.90, 0.55, 0.05)
        min_h_adv = m5.slider("Min Height Edge (in)", 0.5, 5.0, 1.5, 0.5)

        mm_df = advisor.find_physical_mismatch_targets(
            season_year=mm_season,
            own_team=mm_own,
            opp_team=mm_opp,
            min_style_sim=min_sim,
            min_height_adv=min_h_adv,
            max_speed_loss=0.06,
        )
        if not mm_df.empty:
            fig_mm = px.scatter(
                mm_df,
                x="heightAdvIn",
                y="speedDiffMph",
                size="styleSimilarity",
                color="sameArchetype",
                hover_data=["ownPlayer", "oppPlayer", "ownHeight", "oppHeight", "ownWingspanIn", "oppWingspanIn", "wingspanAdvIn"],
                title=f"{mm_own} Same-Type Physical Upgrades vs. {mm_opp} (Not Slower: Speed Δ ≥ -0.06 mph)",
                labels={"heightAdvIn": "Height Advantage (Inches)", "speedDiffMph": "Tracking Speed Advantage (mph)"},
            )
            fig_mm.add_hline(y=0.0, line_dash="dash", line_color="gray")
            st.plotly_chart(fig_mm, use_container_width=True)

            st.dataframe(
                mm_df[
                    ["ownPlayer", "ownArchetype", "ownHeight", "ownWingspanIn", "ownSpeed", "oppPlayer", "oppHeight", "oppWingspanIn", "oppSpeed", "styleSimilarity", "heightAdvIn", "wingspanAdvIn", "speedDiffMph", "mismatchScore"]
                ],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No rotation matchups met the selected filters; try lowering Min Style Similarity or Min Height Edge.")

    # ==================================================================
    # TAB 3: HYDRATION SPONSOR CURVE & STAR-OFF LEADERS
    # ==================================================================
    with tab_gat:
        st.subheader("Empirical Hydration Sponsor Readiness Validation (535,195 Non-Garbage Shots)")
        gt_df = pd.DataFrame(gat_val["gatorade_tier_validation"])
        st_df = pd.DataFrame(sub_bt["star_resting_matrix"])
        ph_df = pd.DataFrame(sub_bt["physical_mismatch_stints"])

        g1, g2 = st.columns(2)
        with g1:
            fig_g = px.bar(
                gt_df,
                x="gatoradeTier",
                y="efgResidual",
                color="gatoradeTier",
                text=gt_df["efgResidual"].map(lambda v: f"{v:+.2%}"),
                title="Within-Player Shooting eFG% Residual by Hydration Sponsor Tier",
                labels={"gatoradeTier": "Hydration Sponsor Tier", "efgResidual": "eFG% vs Player Season Avg"},
            )
            fig_g.update_yaxes(tickformat="+.1%")
            st.plotly_chart(fig_g, use_container_width=True)
            st.dataframe(gt_df, use_container_width=True, hide_index=True)

        with g2:
            st_df["matchupLabel"] = st_df["ownStarState"] + " vs. " + st_df["oppStarState"]
            fig_st = px.bar(
                st_df,
                x="matchupLabel",
                y="homeNet100",
                color="oppStarState",
                text=st_df["homeNet100"].map(lambda v: f"{v:+.2f}"),
                title="Empirical Net Rating/100 by Star Presence vs. Opponent Stars Resting (96,868 Stints)",
                labels={"matchupLabel": "", "homeNet100": "Net Rating / 100 Poss"},
            )
            st.plotly_chart(fig_st, use_container_width=True)
            st.markdown("**Physical Length Without Speed Loss Backtest (Non-Garbage Stints)**")
            st.dataframe(ph_df, use_container_width=True, hide_index=True)

        st.subheader("2025–26 Players Who Punish Opponent Star-Resting Lineups")
        bench_only = st.checkbox("Show Non-Star / Role Players Only", value=True)
        so_disp = star_off[~star_off["isStar"]] if bench_only else star_off
        st.dataframe(
            so_disp[
                ["playerName", "teamTricode", "archetype", "minPerGame", "possOppStarsOff", "rawNetOppStarsOff", "rawNetOppStarsOn", "shrunkNetOppStarsOff", "starOffLift", "avgSpeed", "heightInches", "wingspanInches"]
            ].head(30).round(2),
            use_container_width=True,
            hide_index=True,
        )

    # ==================================================================
    # TAB 4: ROUND 1 END-GAME CO-PILOT (LAST 5:00)
    # ==================================================================
    with tab_end:
        st.subheader("Last-5-Minute End-Game Strategy Co-Pilot (Pace & Possession Outcomes)")
        e1, e2, e3, e4 = st.columns(4)
        preset = e1.selectbox(
            "End-Game Preset",
            [
                "Custom",
                "Keep Lead: Up +5, 2:30 left",
                "Keep Lead: Up +3, 0:32 left",
                "Mount Comeback: Down -6, 2:30 left",
                "Mount Comeback: Down -4, 0:45 left",
                "Tied: Even 0, 0:34 left (2-for-1)",
            ],
        )
        preset_vals = {
            "Keep Lead: Up +5, 2:30 left": (150.0, 5, 0, 0),
            "Keep Lead: Up +3, 0:32 left": (32.0, 3, 0, 1),
            "Mount Comeback: Down -6, 2:30 left": (150.0, -6, 0, 0),
            "Mount Comeback: Down -4, 0:45 left": (45.0, -4, 0, 1),
            "Tied: Even 0, 0:34 left (2-for-1)": (34.0, 0, 0, 1),
        }
        def_clk, def_m, def_ot, def_bon = preset_vals.get(preset, (90.0, -4, 0, 1))
        start_clock = e2.slider("Time Remaining (sec)", 2.0, 300.0, float(def_clk), step=1.0)
        margin_off = e3.slider("Score Margin (Off - Def)", -18, 18, int(def_m), step=1)
        top_k = e4.slider("Similar Games (K)", 40, 200, 100, step=10)

        o1, o2, o3, o4 = st.columns(4)
        is_ot = int(o1.checkbox("Overtime", value=bool(def_ot)))
        is_home_off = int(o2.checkbox("Offense at Home", value=True))
        def_in_bonus = int(o3.checkbox("Defense in Bonus", value=bool(def_bon)))
        is_playoff = int(o4.checkbox("Playoff Game", value=False))

        with st.expander("⚙️ End-Game Strategy Assumptions & Sensitivity Overrides", expanded=False):
            as1, as2, as3, as4 = st.columns(4)
            eg_prior_w = as1.slider("Empirical-Bayes Prior Weight", 10, 150, 50, 10, key="eg_pw")
            eg_3pt_mult = as2.slider("3PT Make Multiplier", 0.75, 1.30, 1.00, 0.05, key="eg_3m")
            eg_rim_mult = as3.slider("Rim / FT Efficiency Multiplier", 0.75, 1.30, 1.00, 0.05, key="eg_rm")
            eg_tov_mult = as4.slider("Turnover Risk Multiplier", 0.70, 1.40, 1.00, 0.05, key="eg_tm")

        res = rec.evaluate_strategies(
            start_clock=start_clock,
            margin_off=margin_off,
            is_ot=is_ot,
            is_home_off=is_home_off,
            is_playoff=is_playoff,
            def_in_bonus=def_in_bonus,
            top_k=top_k,
            prior_w=float(eg_prior_w),
            three_pt_mult=float(eg_3pt_mult),
            rim_ft_mult=float(eg_rim_mult),
            tov_mult=float(eg_tov_mult),
        )

        role_badge = (
            "🛡️ KEEP THE LEAD" if res["role"] == "Leading"
            else ("🔥 MOUNT A COMEBACK" if res["role"] == "Trailing" else "⚖️ TIED END-GAME")
        )
        top = res["top_recommendation"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Situation Mode", role_badge, f"Margin {margin_off:+d} @ {fmt_clock(start_clock)}")
        c2.metric("Model Win Probability", f"{res['model_wp']:.1%}", "Spline GAM")
        ci_l, ci_h = res["similar_ci_95"]
        c3.metric(f"Similar Games Win% (n={res['similar_n']})", f"{res['similar_win_rate']:.1%}", f"95% CI: {ci_l:.1%}–{ci_h:.1%}")
        if top:
            c4.metric("Top Strategy", top["paceTier"], f"ΔWP {top['expectedWPDelta']:+.2%} | {top['expectedPPP']:.2f} PPP")

        col_left, col_right = st.columns([1.2, 1.0])
        with col_left:
            sdf = res["strategy_recommendations"].copy()
            if not sdf.empty:
                fig_strat = px.bar(
                    sdf.sort_values("expectedWPDelta", ascending=True),
                    x="expectedWPDelta",
                    y="strategy",
                    color="paceTier",
                    orientation="h",
                    text=sdf.sort_values("expectedWPDelta", ascending=True)["expectedWPDelta"].map(lambda v: f"{v:+.2%}"),
                    title="Expected Net Win Probability Change (ΔWP) by Pace × Shot Strategy",
                )
                fig_strat.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10))
                st.plotly_chart(fig_strat, use_container_width=True)
        with col_right:
            w_prof = res["winners_profile"]
            l_prof = res["losers_profile"]
            if w_prof and l_prof:
                comp_rows = [
                    ("Games", w_prof["n"], l_prof["n"], "{:.0f}"),
                    ("Rest-of-Game Pace", w_prof["avg_rem_sec_per_poss"], l_prof["avg_rem_sec_per_poss"], "{:.1f}s"),
                    ("Rest-of-Game PPP", w_prof["rem_ppp"], l_prof["rem_ppp"], "{:.2f}"),
                    ("Rest-of-Game 3PA%", w_prof["rem_3pa_rate"], l_prof["rem_3pa_rate"], "{:.1%}"),
                    ("Rest-of-Game TOV%", w_prof["rem_tov_rate"], l_prof["rem_tov_rate"], "{:.1%}"),
                    ("Rest-of-Game Live TOV%", w_prof["rem_live_tov_rate"], l_prof["rem_live_tov_rate"], "{:.1%}"),
                ]
                bp_df = pd.DataFrame([{"Metric": m, "Winners": fmt.format(wv), "Losers": fmt.format(lv)} for m, wv, lv, fmt in comp_rows])
                st.markdown("**Winners vs. Losers Blueprint (Matched Situations)**")
                st.dataframe(bp_df, use_container_width=True, hide_index=True)

        sg = res["similar_games"].copy()
        if not sg.empty:
            sg["Outcome"] = sg["offWon"].map({1: "Won", 0: "Lost"})
            sg["Clock"] = sg["startClock"].map(fmt_clock)
            st.dataframe(sg[["gameId", "season", "offTricode", "defTricode", "Clock", "marginOffStart", "possSeconds", "paceTier", "outcome", "pointsOff", "Outcome"]], use_container_width=True, hide_index=True)

        # ------------------------------------------------------------------
        # STEP 1: INTENTIONAL FOUL, FOUL-UP-3 & CLUTCH FT% TARGETABILITY
        # ------------------------------------------------------------------
        st.markdown("---")
        st.subheader("⚖️ Intentional Foul Optimizer, Foul-Up-3 & Empirical-Bayes Clutch FT%")
        ft_c1, ft_c2, ft_c3 = st.columns(3)
        ft_season = ft_c1.selectbox("Roster Season", ["2026-27", "2025-26", "2024-25", "2023-24"], index=0, key="eg_ft_season")
        ft_teams = sorted(profiles[profiles["seasonYear"] == ft_season]["teamTricode"].dropna().unique().tolist())
        eg_own_team = ft_c2.selectbox("Your Team", ft_teams, index=ft_teams.index("OKC") if "OKC" in ft_teams else 0, key="eg_own_team")
        eg_opp_team = ft_c3.selectbox("Opponent Team", ft_teams, index=ft_teams.index("BOS") if "BOS" in ft_teams else min(1, len(ft_teams) - 1), key="eg_opp_team")

        eg_own_roster = advisor.get_team_roster(ft_season, eg_own_team, rotation_only=True)
        eg_opp_roster = advisor.get_team_roster(ft_season, eg_opp_team, rotation_only=True)
        eg_own_map = {int(r["playerId"]): f"{r['playerName']} ({r['archetype']})" for _, r in eg_own_roster.iterrows()}
        eg_opp_map = {int(r["playerId"]): f"{r['playerName']} ({r['archetype']})" for _, r in eg_opp_roster.iterrows()}

        lu_c1, lu_c2 = st.columns(2)
        with lu_c1:
            eg_opp_on = st.multiselect(
                f"{eg_opp_team} Closing 5 On Court (Foul Targets)",
                options=list(eg_opp_map.keys()),
                default=list(eg_opp_map.keys())[:5],
                format_func=lambda pid: eg_opp_map.get(pid, str(pid)),
                max_selections=5,
                key="eg_opp_on",
            )
        with lu_c2:
            eg_own_on = st.multiselect(
                f"{eg_own_team} Closing 5 On Court (Remaining Rotation = Bench Inbounders)",
                options=list(eg_own_map.keys()),
                default=list(eg_own_map.keys())[:5],
                format_func=lambda pid: eg_own_map.get(pid, str(pid)),
                max_selections=5,
                key="eg_own_on",
            )

        eg_own_bench = [pid for pid in eg_own_map.keys() if pid not in set(eg_own_on)]
        ft_ranked = rank_foul_targets_and_inbounders(
            clutch_ft_df,
            opp_on_ids=eg_opp_on,
            own_bench_ids=eg_own_bench,
            season_year=ft_season,
            own_on_ids=eg_own_on,
        )
        opp_ft_arr = ft_ranked["foulTargets"]["shrunkClutchFtPct"].tolist() if not ft_ranked["foulTargets"].empty else [0.78]
        own_ft_avg = float(ft_ranked["ownOnCourtFtSummary"]["shrunkClutchFtPct"].mean()) if not ft_ranked["ownOnCourtFtSummary"].empty else 0.82

        fw_col1, fw_col2 = st.columns(2)
        with fw_col1:
            st.markdown("#### 1. Trailing Intentional Foul vs. Defend Straight Up")
            tr1, tr2, tr3 = st.columns(3)
            tr_clk = tr1.slider("Clock Left (sec)", 4.0, 60.0, 22.0, 1.0, key="tr_clk")
            tr_m = tr2.slider("Trailing Margin", -8, -1, -3, 1, key="tr_m")
            tr_to = tr3.slider("Own Timeouts Left", 0, 4, 1, 1, key="tr_to")
            tr4, tr5 = st.columns(2)
            tr_bonus = tr4.checkbox("Opponent in Bonus", value=True, key="tr_bonus")
            tr_use_lineup = tr5.checkbox("Use Selected Opp Lineup Shrunk FT%", value=True, key="tr_use_lu")
            tr_manual_ft = st.slider("Manual Opp FT% Override", 0.50, 0.95, float(np.clip(ft_ranked["worstTargetableFtPct"], 0.50, 0.95)), 0.01, key="tr_man_ft", disabled=tr_use_lineup)

            tr_res = evaluate_trailing_foul_strategy(
                recommender=rec,
                seconds_remaining=tr_clk,
                margin=tr_m,
                opp_in_bonus=tr_bonus,
                timeouts_left=tr_to,
                opp_on_ft_pct=opp_ft_arr if tr_use_lineup else tr_manual_ft,
                is_home_trailing=is_home_off,
                is_ot=is_ot,
                is_playoff=is_playoff,
                include_boundary_analysis=True,
            )
            b_an = tr_res["boundaryAnalysis"]
            tm1, tm2, tm3 = st.columns(3)
            tm1.metric("Decision", tr_res["recommendation"].replace("_", " "), f"ΔWP {tr_res['wpDelta']:+.2%}")
            tm2.metric("WP Foul vs Defend", f"{tr_res['wpFoul']:.1%} vs {tr_res['wpDefend']:.1%}", f"Eff Opp FT {tr_res['effectiveOppFtPct']:.1%}")
            tm3.metric("Break-Even Clock / FT%", f"{b_an.get('breakevenClockSec', 'N/A')}s", f"FT% ≤ {b_an.get('breakevenOppFtPct', 0.0):.1%}" if b_an.get("breakevenOppFtPct") else "N/A")
            st.info(tr_res["reason"])

            clk_curve_df = pd.DataFrame(b_an.get("clockCurve", []))
            if not clk_curve_df.empty:
                fig_tr = go.Figure()
                fig_tr.add_trace(go.Scatter(x=clk_curve_df["clockSec"], y=clk_curve_df["wpFoul"], mode="lines+markers", name="Intentional Foul WP"))
                fig_tr.add_trace(go.Scatter(x=clk_curve_df["clockSec"], y=clk_curve_df["wpDefend"], mode="lines+markers", name="Defend Straight Up WP"))
                fig_tr.add_vline(x=tr_clk, line_dash="dash", line_color="orange")
                fig_tr.update_layout(title="Trailing Foul vs. Defend WP Across Clock Remaining", xaxis_title="Seconds Remaining", yaxis_tickformat=".1%", height=290, margin=dict(l=10, r=10, t=35, b=10))
                st.plotly_chart(fig_tr, use_container_width=True, key="tr_clk_curve_chart")

        with fw_col2:
            st.markdown("#### 2. Foul Up 3 vs. Defend Straight Up")
            u1, u2, u3 = st.columns(3)
            up3_clk = u1.slider("Clock Left (sec)", 1.5, 24.0, 9.0, 0.5, key="up3_clk")
            up3_opp_3p = u2.slider("Opp 3PT%", 0.25, 0.50, 0.36, 0.01, key="up3_3p")
            up3_opp_ft = u3.slider("Opp FT%", 0.55, 0.92, float(np.clip(np.mean(opp_ft_arr), 0.55, 0.92)), 0.01, key="up3_opp_ft")
            u4, u5, u6 = st.columns(3)
            up3_own_ft = u4.slider("Own Inbounder FT%", 0.65, 0.94, float(np.clip(own_ft_avg, 0.65, 0.94)), 0.01, key="up3_own_ft")
            up3_oreb = u5.slider("Int-Miss OREB%", 0.12, 0.38, 0.249, 0.01, key="up3_oreb")
            up3_opp_to = u6.slider("Opp Timeouts Left", 0, 3, 1, 1, key="up3_opp_to")

            up3_res = evaluate_foul_up_3(
                recommender=rec,
                seconds_remaining=up3_clk,
                opp_ft_pct=up3_opp_ft,
                opp_3p_pct=up3_opp_3p,
                own_ft_pct=up3_own_ft,
                oreb_prob=up3_oreb,
                opp_timeouts_left=up3_opp_to,
                is_home_leading=is_home_off,
                is_ot=is_ot,
                is_playoff=is_playoff,
            )
            um1, um2, um3 = st.columns(3)
            um1.metric("Decision", up3_res["recommendation"].replace("_", " "), f"ΔWP {up3_res['wpDelta']:+.2%}")
            um2.metric("WP Foul Up 3", f"{up3_res['wpFoulUp3']:.2%}", f"Opp FT2: {up3_res['opponentOptimalFt2Choice']}")
            um3.metric("WP Defend Straight", f"{up3_res['wpDefendStraightUp']:.2%}", f"3PT Foul Risk: {up3_res['breakdown']['defend3ptFoulRisk']:.1%}")
            st.info(up3_res["reason"])

            sens_3p_df = pd.DataFrame(up3_res["sensitivity"]["byOpp3pPct"])
            if not sens_3p_df.empty:
                fig_u3 = go.Figure()
                fig_u3.add_trace(go.Bar(x=sens_3p_df["opp3pPct"].map(lambda v: f"{v:.0%}"), y=sens_3p_df["wpDelta"], text=sens_3p_df["wpDelta"].map(lambda v: f"{v:+.2%}"), name="WPΔ (Foul - Defend)"))
                fig_u3.add_hline(y=0.0, line_dash="dash", line_color="gray")
                fig_u3.update_layout(title="Foul-Up-3 Advantage (WPΔ) by Opponent 3PT%", xaxis_title="Opponent 3PT%", yaxis_tickformat="+.1%", height=290, margin=dict(l=10, r=10, t=35, b=10))
                st.plotly_chart(fig_u3, use_container_width=True, key="up3_sens_chart")

        st.markdown("#### 3. Empirical-Bayes Shrinkage Clutch FT% & Targetability")
        ft_t1, ft_t2 = st.columns(2)
        with ft_t1:
            st.markdown(f"**Who to Intentionally Foul ({eg_opp_team} On-Court)**")
            f_targets = ft_ranked["foulTargets"].copy()
            if not f_targets.empty:
                st.dataframe(
                    f_targets[["playerName", "archetype", "shrunkClutchFtPct", "rawClutchFtPct", "clutchFta", "ballHandlerTouchProb", "targetabilityScore", "foulRecommendationNote"]].style.format(
                        {"shrunkClutchFtPct": "{:.1%}", "rawClutchFtPct": "{:.1%}", "ballHandlerTouchProb": "{:.0%}", "targetabilityScore": "{:.1f}"}
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
        with ft_t2:
            st.markdown(f"**Who to Sub In for Inbound / FT Safety ({eg_own_team} Bench)**")
            in_cand = ft_ranked["inboundCandidates"].copy()
            if not in_cand.empty:
                st.dataframe(
                    in_cand[["playerName", "archetype", "shrunkClutchFtPct", "rawClutchFtPct", "clutchFta", "astPct", "inboundSafetyScore"]].style.format(
                        {"shrunkClutchFtPct": "{:.1%}", "rawClutchFtPct": "{:.1%}", "astPct": "{:.1%}", "inboundSafetyScore": "{:.1f}"}
                    ),
                    use_container_width=True,
                    hide_index=True,
                )

        # ------------------------------------------------------------------
        # STEP 3: OPPONENT LATE-GAME VULNERABILITY & ROTATION WINDOWS
        # ------------------------------------------------------------------
        st.markdown("---")
        sc_c1, sc_c2 = st.columns([1.2, 1.0])
        sc_opp_team = sc_c1.selectbox("Opponent to Scout (Late-Game Vulnerability & Star Rest)", ft_teams, index=ft_teams.index(eg_opp_team) if eg_opp_team in ft_teams else 0, key="eg_sc_opp")
        sc_season = sc_c2.selectbox("Scouting Season Scope", ["ALL", "2026-27", "2025-26", "2024-25", "2023-24"], index=0, key="eg_sc_season")
        render_opponent_vulnerability_card(vuln_df, sc_opp_team, season_year=sc_season)

        vuln_slice = vuln_df[vuln_df["seasonYear"] == sc_season].sort_values("vulnerabilityScore", ascending=True).copy()
        if not vuln_slice.empty:
            vuln_slice["highlight"] = np.where(vuln_slice["teamTricode"] == sc_opp_team, sc_opp_team, "Other Teams")
            fig_vuln = px.bar(
                vuln_slice,
                x="vulnerabilityScore",
                y="teamTricode",
                color="highlight",
                orientation="h",
                hover_data=["lateTovRate", "oppLate3pPctAllowed", "oppLateRimPctAllowed", "shrunkLeadBlownRate", "primaryAttackTactic"],
                title=f"League-Wide Late-Game Vulnerability Score ({sc_season}) — Highlighting {sc_opp_team}",
                labels={"vulnerabilityScore": "Vulnerability Score (0–100)", "teamTricode": "Team"},
            )
            fig_vuln.update_layout(height=420, showlegend=False, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_vuln, use_container_width=True, key="eg_vuln_rank_chart")

        render_opponent_rotation_timeline(rot_df, sc_opp_team, season_year=sc_season, key_prefix="end")

    # ==================================================================
    # TAB 5: COMEBACK & PACE LANDSCAPE
    # ==================================================================
    with tab_pace:
        cb_df = pd.DataFrame(eval_summary["comeback_rates_from_5m"])
        rp_df = pd.DataFrame(eval_summary["role_pace_summary"])
        c1, c2 = st.columns(2)
        with c1:
            fig_cb = go.Figure()
            fig_cb.add_trace(go.Bar(name="Trailing Comeback Win%", x=cb_df["deficit_bucket_at_5m"], y=cb_df["comeback_win_rate"]))
            fig_cb.add_trace(go.Bar(name="Leader Hold Win%", x=cb_df["deficit_bucket_at_5m"], y=cb_df["leader_hold_rate"]))
            fig_cb.update_layout(barmode="stack", title="Win Rates from 5:00 Q4 Mark by Deficit", yaxis_tickformat=".0%", height=360)
            st.plotly_chart(fig_cb, use_container_width=True)
        with c2:
            fig_rp = px.bar(rp_df, x="offRole", y="mean_wp_delta", color="paceTier", barmode="group", title="Empirical ΔWP by Role × Pace Tier (Margin ≤ 8, Last 4:00)")
            fig_rp.update_yaxes(tickformat="+.2%")
            st.plotly_chart(fig_rp, use_container_width=True)
        st.dataframe(rp_df, use_container_width=True, hide_index=True)

    # ==================================================================
    # TAB 6: 2026-27 GAME REPLAY & VALIDATION
    # ==================================================================
    with tab_rep:
        live_meta = meta_df[meta_df["dataSource"] == "live_2026_27"].sort_values("gameDate", ascending=False)
        if not live_meta.empty:
            game_opts = {
                f"{r['gameDate']} | {r['awayTricode']} @ {r['homeTricode']} ({int(r['finalScoreAway'])}-{int(r['finalScoreHome'])}) [{r['gameId']}]": r["gameId"]
                for _, r in live_meta.iterrows()
            }
            sel_label = st.selectbox("Select 2026–27 Close Game", list(game_opts.keys()))
            sel_gid = game_opts[sel_label]
            g_df = rec.df[(rec.df["gameId"] == sel_gid) & (rec.df["period"] == 4)].copy()
            g_df = rec._attach_post_possession_wp(g_df)
            if not g_df.empty:
                g_df["homeWP"] = np.where(g_df["isHomeOff"] == 1, g_df["predOffWP"], 1.0 - g_df["predOffWP"])
                fig_wp = px.line(g_df, x="startClock", y="homeWP", markers=True, hover_data=["offTricode", "marginOffStart", "possSeconds", "outcome"], title="Home Team Win Probability (Last 5:00)")
                fig_wp.update_xaxes(autorange="reversed")
                fig_wp.update_yaxes(tickformat=".0%", range=[0, 1])
                st.plotly_chart(fig_wp, use_container_width=True)

        m_df = pd.DataFrame(eval_summary["subset_metrics"]).T.reset_index().rename(columns={"index": "Split"})
        st.dataframe(m_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
