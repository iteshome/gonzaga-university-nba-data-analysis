"""Unified NBA Sideline iPad & Front-Office Workbench (Coaches + GMs)."""

from __future__ import annotations

import html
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
from src.gm_engine import audit_team_roster, find_gm_specialists, simulate_roster_swap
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
    page_title="Gonzaga NBA Sideline & GM Workbench",
    page_icon="🏀",
    layout="wide",
    initial_sidebar_state="collapsed",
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


def _inject_sideline_css() -> None:
    """Apply iPad-ready sticky bar styling, adaptive touch targets, and concise card UI."""
    st.markdown(
        """
        <style>
        :root {
            --target-size: 32px;
        }
        @media (pointer: coarse) {
            :root {
                --target-size: 44px;
            }
        }
        [data-testid="stMainBlockContainer"] {
            padding-top: 1.25rem;
            padding-bottom: 2.5rem;
            scroll-padding-top: 9rem;
        }
        /* Keep ancestors of the sticky sideline bar overflow-visible so sticky works reliably */
        [data-testid="stMainBlockContainer"]:has(.st-key-sideline_bar),
        .stVerticalBlock:has(.st-key-sideline_bar),
        [data-testid="stElementContainer"]:has(.st-key-sideline_bar) {
            overflow: visible !important;
            overflow-anchor: none;
        }
        .st-key-sideline_bar {
            position: -webkit-sticky;
            position: sticky;
            top: 3.1rem;
            z-index: 95;
            container-type: scroll-state;
            container-name: sideline-bar;
            background: color-mix(in srgb, var(--background-color, #0e1117) 92%, transparent);
            -webkit-backdrop-filter: blur(12px);
            backdrop-filter: blur(12px);
            border: 1px solid color-mix(in srgb, var(--text-color, #fafafa) 16%, transparent);
            border-radius: 14px;
            padding: 0.6rem 0.9rem 0.45rem;
            margin-bottom: 0.9rem;
            box-shadow: 0 6px 20px rgba(0, 0, 0, 0.18);
            transition: box-shadow 0.2s ease, border-color 0.2s ease;
        }
        @container sideline-bar scroll-state(stuck: top) {
            .st-key-sideline_bar {
                box-shadow: 0 10px 28px rgba(0, 0, 0, 0.30);
                border-color: rgba(249, 115, 22, 0.55);
            }
        }
        .score-strip {
            display: flex;
            flex-wrap: wrap;
            gap: 0.65rem;
            align-items: center;
            justify-content: space-between;
            padding-top: 0.35rem;
            margin-top: 0.25rem;
            border-top: 1px solid color-mix(in srgb, var(--text-color, #fafafa) 12%, transparent);
            font-size: 0.92rem;
        }
        .score-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            font-weight: 600;
            background: color-mix(in srgb, var(--secondary-background-color, #1e293b) 88%, transparent);
            border: 1px solid color-mix(in srgb, var(--text-color, #fafafa) 14%, transparent);
        }
        .sideline-card {
            border-radius: 14px;
            padding: 0.85rem 1rem;
            min-block-size: 132px;
            background: var(--secondary-background-color, rgba(30, 41, 59, 0.55));
            border: 1px solid color-mix(in srgb, var(--text-color, #fafafa) 14%, transparent);
            border-left-width: 5px;
            margin-bottom: 0.5rem;
        }
        .sideline-card--green { border-left-color: #22c55e; }
        .sideline-card--amber { border-left-color: #f59e0b; }
        .sideline-card--red { border-left-color: #ef4444; }
        .sideline-card--blue { border-left-color: #38bdf8; }
        .sideline-kicker {
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            opacity: 0.78;
            margin-bottom: 0.25rem;
        }
        .sideline-headline {
            font-size: 1.15rem;
            font-weight: 700;
            line-height: 1.25;
            margin-bottom: 0.35rem;
        }
        .sideline-sub {
            font-size: 0.88rem;
            line-height: 1.38;
            opacity: 0.88;
        }
        button,
        [data-baseweb="select"],
        [data-testid="stSegmentedControl"] button,
        [data-testid="stPills"] button {
            min-block-size: var(--target-size);
        }
        h1, h2, h3 { text-wrap: balance; }
        p, .stCaption { text-wrap: pretty; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _sideline_card_html(kicker: str, headline: str, body: str, tone: str = "blue") -> str:
    return (
        f'<div class="sideline-card sideline-card--{html.escape(tone)}">'
        f'<div class="sideline-kicker">{html.escape(kicker)}</div>'
        f'<div class="sideline-headline">{html.escape(headline)}</div>'
        f'<div class="sideline-sub">{html.escape(body)}</div>'
        f"</div>"
    )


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

    st.markdown(f"#### 🕵️ {card['teamTricode']} Late-Game Vulnerability ({card['vulnerabilityTier']})")
    st.caption(season_note)

    vc1, vc2, vc3, vc4, vc5, vc6 = st.columns(6)
    vc1.metric("Vulnerability", f"{card['vulnerabilityScore']:.1f}/100", f"Rank #{ranks['vulnerabilityRank']}/{n_teams}")
    vc2.metric("Late-Game TOV%", f"{card['lateTovRate']:.1%}", f"#{ranks['lateTovRank']}/{n_teams} | Live {card['lateLiveTovRate']:.1%}")
    vc3.metric("Opp 3P% Allowed", f"{card['oppLate3pPctAllowed']:.1%}", f"Rank #{ranks['opp3pAllowedRank']}/{n_teams}")
    vc4.metric("Opp Rim% Allowed", f"{card['oppLateRimPctAllowed']:.1%}", f"Rank #{ranks['oppRimAllowedRank']}/{n_teams}")
    vc5.metric("Team Clutch FT%", f"{card['lateFtPct']:.1%}", f"Weak FT #{ranks['weakestFtRank']}/{n_teams}")
    vc6.metric("Lead Blown (≥5)", f"{card['shrunkLeadBlownRate']:.1%}", f"{card['leadBlownCount']}/{card['leadUp5Games']} | CB Win {card['comebackWinRate']:.1%}")

    st.info(
        f"**Primary Attack Tactic:** `{card['primaryAttackTactic']}` • "
        f"**Plan:** {', '.join(card['recommendations']) if card['recommendations'] else 'Standard execution'}\n\n"
        f"{card['vulnerabilitySummary']} | **Weakest Closing Unit:** `{card['worstClosingLineup']}` ({card['worstClosingLineupNetRtg']:+.1f} NetRtg)."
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
        height=310,
        margin=dict(l=10, r=10, t=30, b=10),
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


def _render_endgame_copilot_block(
    eng: dict,
    own_tri_default: str,
    opp_tri_default: str,
    default_clock: float,
    default_margin: int,
    default_ot: int,
    default_bonus: int,
    own_on_ids_init: list[int] | None = None,
    opp_on_ids_init: list[int] | None = None,
    is_home_default: bool = True,
    own_to_default: int = 1,
    opp_to_default: int = 1,
    key_prefix: str = "eg",
) -> None:
    """Reusable Last-5:00 Pace, Intentional Foul, Foul-Up-3 & Clutch FT Co-Pilot block."""
    rec: EndGameRecommender = eng["rec"]
    advisor: SubstitutionAdvisor = eng["advisor"]
    profiles: pd.DataFrame = eng["profiles"]
    clutch_ft_df: pd.DataFrame = eng["clutch_ft"]

    with st.expander("Scenario & Lineup Inputs (Seeded from Live Game — Tap to Override)", expanded=False):
        e1, e2, e3, e4 = st.columns(4)
        preset = e1.selectbox(
            "Quick Scenario Preset",
            [
                "Use Current Game / Sliders",
                "Keep Lead: Up +5, 2:30 left",
                "Keep Lead: Up +3, 0:32 left",
                "Mount Comeback: Down -6, 2:30 left",
                "Mount Comeback: Down -4, 0:45 left",
                "Tied: Even 0, 0:34 left (2-for-1)",
            ],
            key=f"{key_prefix}_preset",
        )
        preset_vals = {
            "Keep Lead: Up +5, 2:30 left": (150.0, 5, 0, 0),
            "Keep Lead: Up +3, 0:32 left": (32.0, 3, 0, 1),
            "Mount Comeback: Down -6, 2:30 left": (150.0, -6, 0, 0),
            "Mount Comeback: Down -4, 0:45 left": (45.0, -4, 0, 1),
            "Tied: Even 0, 0:34 left (2-for-1)": (34.0, 0, 0, 1),
        }
        def_clk, def_m, def_ot, def_bon = preset_vals.get(
            preset,
            (float(np.clip(default_clock, 2.0, 300.0)), int(np.clip(default_margin, -18, 18)), int(default_ot), int(default_bonus)),
        )
        start_clock = e2.slider("Time Remaining (sec)", 2.0, 300.0, float(def_clk), step=1.0, key=f"{key_prefix}_clk")
        margin_off = e3.slider("Score Margin (Off - Def)", -18, 18, int(def_m), step=1, key=f"{key_prefix}_m")
        top_k = e4.slider("Similar Games (K)", 40, 200, 100, step=10, key=f"{key_prefix}_k")

        o1, o2, o3, o4 = st.columns(4)
        is_ot = int(o1.checkbox("Overtime", value=bool(def_ot), key=f"{key_prefix}_ot"))
        is_home_off = int(o2.checkbox("Offense at Home", value=bool(is_home_default), key=f"{key_prefix}_home"))
        def_in_bonus = int(o3.checkbox("Defense in Bonus", value=bool(def_bon), key=f"{key_prefix}_bon"))
        is_playoff = int(o4.checkbox("Playoff Game", value=False, key=f"{key_prefix}_po"))

        as1, as2, as3, as4 = st.columns(4)
        eg_prior_w = as1.slider("Empirical-Bayes Prior Weight", 10, 150, 50, 10, key=f"{key_prefix}_pw")
        eg_3pt_mult = as2.slider("3PT Make Multiplier", 0.75, 1.30, 1.00, 0.05, key=f"{key_prefix}_3m")
        eg_rim_mult = as3.slider("Rim / FT Efficiency Multiplier", 0.75, 1.30, 1.00, 0.05, key=f"{key_prefix}_rm")
        eg_tov_mult = as4.slider("Turnover Risk Multiplier", 0.70, 1.40, 1.00, 0.05, key=f"{key_prefix}_tm")

        ft_c1, ft_c2, ft_c3 = st.columns(3)
        ft_season = ft_c1.selectbox("Roster Season", ["2026-27", "2025-26", "2024-25", "2023-24"], index=0, key=f"{key_prefix}_ft_season")
        ft_teams = sorted(profiles[profiles["seasonYear"] == ft_season]["teamTricode"].dropna().unique().tolist())
        eg_own_team = ft_c2.selectbox("Your Team", ft_teams, index=ft_teams.index(own_tri_default) if own_tri_default in ft_teams else 0, key=f"{key_prefix}_own_team")
        eg_opp_team = ft_c3.selectbox("Opponent Team", ft_teams, index=ft_teams.index(opp_tri_default) if opp_tri_default in ft_teams else min(1, len(ft_teams) - 1), key=f"{key_prefix}_opp_team")

        eg_own_roster = advisor.get_team_roster(ft_season, eg_own_team, rotation_only=True)
        eg_opp_roster = advisor.get_team_roster(ft_season, eg_opp_team, rotation_only=True)
        eg_own_map = {int(r["playerId"]): f"{r['playerName']} ({r['archetype']})" for _, r in eg_own_roster.iterrows()}
        eg_opp_map = {int(r["playerId"]): f"{r['playerName']} ({r['archetype']})" for _, r in eg_opp_roster.iterrows()}
        def_own_5 = [pid for pid in (own_on_ids_init or []) if pid in eg_own_map][:5] or list(eg_own_map.keys())[:5]
        def_opp_5 = [pid for pid in (opp_on_ids_init or []) if pid in eg_opp_map][:5] or list(eg_opp_map.keys())[:5]

        lu_c1, lu_c2 = st.columns(2)
        eg_opp_on = lu_c1.multiselect(
            f"{eg_opp_team} 5 On Court (Foul Targets)",
            options=list(eg_opp_map.keys()),
            default=def_opp_5,
            format_func=lambda pid: eg_opp_map.get(pid, str(pid)),
            max_selections=5,
            key=f"{key_prefix}_opp_on",
        )
        eg_own_on = lu_c2.multiselect(
            f"{eg_own_team} 5 On Court (Bench = Inbounders)",
            options=list(eg_own_map.keys()),
            default=def_own_5,
            format_func=lambda pid: eg_own_map.get(pid, str(pid)),
            max_selections=5,
            key=f"{key_prefix}_own_on",
        )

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
        else ("🔥 MOUNT COMEBACK" if res["role"] == "Trailing" else "⚖️ TIED END-GAME")
    )
    top = res["top_recommendation"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Situation Mode", role_badge, f"Margin {margin_off:+d} @ {fmt_clock(start_clock)}")
    c2.metric("Model Win Prob", f"{res['model_wp']:.1%}", "Spline GAM")
    ci_l, ci_h = res["similar_ci_95"]
    c3.metric(f"Matched Games (n={res['similar_n']})", f"{res['similar_win_rate']:.1%}", f"95% CI: {ci_l:.1%}–{ci_h:.1%}")
    if top:
        c4.metric("Top Pace Call", top["paceTier"], f"ΔWP {top['expectedWPDelta']:+.2%} | {top['expectedPPP']:.2f} PPP")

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
                title="Expected Net Win Probability Change (ΔWP) by Pace × Shot Profile",
            )
            fig_strat.update_layout(height=320, margin=dict(l=10, r=10, t=35, b=10))
            st.plotly_chart(fig_strat, use_container_width=True, key=f"{key_prefix}_strat_chart")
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
            st.markdown("**Winners vs. Losers Blueprint**")
            st.dataframe(bp_df, use_container_width=True, hide_index=True)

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

    st.markdown("---")
    st.markdown("### ⚖️ Intentional Foul, Foul-Up-3 & Empirical-Bayes Clutch FT%")
    fw_col1, fw_col2 = st.columns(2)
    with fw_col1:
        st.markdown("#### 1. Trailing Intentional Foul vs. Defend")
        tr_default_clk = float(np.clip(start_clock, 4.0, 60.0))
        tr_default_m = int(np.clip(margin_off if margin_off < 0 else -3, -8, -1))
        tr_res = evaluate_trailing_foul_strategy(
            recommender=rec,
            seconds_remaining=tr_default_clk,
            margin=tr_default_m,
            opp_in_bonus=bool(def_in_bonus),
            timeouts_left=int(own_to_default),
            opp_timeouts_left=int(opp_to_default),
            opp_on_ft_pct=opp_ft_arr,
            is_home_trailing=is_home_off,
            is_ot=is_ot,
            is_playoff=is_playoff,
            include_boundary_analysis=True,
        )
        b_an = tr_res["boundaryAnalysis"]
        tm1, tm2, tm3 = st.columns(3)
        tm1.metric("Call", tr_res["recommendation"].replace("_", " "), f"ΔWP {tr_res['wpDelta']:+.2%}")
        tm2.metric("WP Foul vs Defend", f"{tr_res['wpFoul']:.1%} vs {tr_res['wpDefend']:.1%}", f"Opp FT {tr_res['effectiveOppFtPct']:.1%}")
        tm3.metric("Break-Even Clock", f"{b_an.get('breakevenClockSec', 'N/A')}s", f"FT% ≤ {b_an.get('breakevenOppFtPct', 0.0):.1%}" if b_an.get("breakevenOppFtPct") else "N/A")
        st.info(tr_res["reason"])

        with st.expander("Trailing Foul Sensitivity Curve", expanded=False):
            clk_curve_df = pd.DataFrame(b_an.get("clockCurve", []))
            if not clk_curve_df.empty:
                fig_tr = go.Figure()
                fig_tr.add_trace(go.Scatter(x=clk_curve_df["clockSec"], y=clk_curve_df["wpFoul"], mode="lines+markers", name="Intentional Foul WP"))
                fig_tr.add_trace(go.Scatter(x=clk_curve_df["clockSec"], y=clk_curve_df["wpDefend"], mode="lines+markers", name="Defend Straight Up WP"))
                fig_tr.add_vline(x=tr_default_clk, line_dash="dash", line_color="orange")
                fig_tr.update_layout(height=270, xaxis_title="Seconds Remaining", yaxis_tickformat=".1%", margin=dict(l=10, r=10, t=20, b=10))
                st.plotly_chart(fig_tr, use_container_width=True, key=f"{key_prefix}_tr_chart")

    with fw_col2:
        st.markdown("#### 2. Foul Up 3 vs. Defend")
        up3_clk = float(np.clip(start_clock, 1.5, 24.0))
        up3_res = evaluate_foul_up_3(
            recommender=rec,
            seconds_remaining=up3_clk,
            opp_ft_pct=float(np.clip(np.mean(opp_ft_arr), 0.55, 0.92)),
            opp_3p_pct=0.36,
            own_ft_pct=float(np.clip(own_ft_avg, 0.65, 0.94)),
            opp_timeouts_left=int(opp_to_default),
            is_home_leading=is_home_off,
            is_ot=is_ot,
            is_playoff=is_playoff,
        )
        um1, um2, um3 = st.columns(3)
        um1.metric("Call", up3_res["recommendation"].replace("_", " "), f"ΔWP {up3_res['wpDelta']:+.2%}")
        um2.metric("WP Foul Up 3", f"{up3_res['wpFoulUp3']:.2%}", f"FT2: {up3_res['opponentOptimalFt2Choice']}")
        um3.metric("WP Defend", f"{up3_res['wpDefendStraightUp']:.2%}", f"3PT Foul Risk {up3_res['breakdown']['defend3ptFoulRisk']:.1%}")
        st.info(up3_res["reason"])

        with st.expander("Foul-Up-3 Sensitivity by Opponent 3P%", expanded=False):
            sens_3p_df = pd.DataFrame(up3_res["sensitivity"]["byOpp3pPct"])
            if not sens_3p_df.empty:
                fig_u3 = go.Figure()
                fig_u3.add_trace(go.Bar(x=sens_3p_df["opp3pPct"].map(lambda v: f"{v:.0%}"), y=sens_3p_df["wpDelta"], text=sens_3p_df["wpDelta"].map(lambda v: f"{v:+.2%}"), name="WPΔ"))
                fig_u3.add_hline(y=0.0, line_dash="dash", line_color="gray")
                fig_u3.update_layout(height=270, xaxis_title="Opponent 3PT%", yaxis_tickformat="+.1%", margin=dict(l=10, r=10, t=20, b=10))
                st.plotly_chart(fig_u3, use_container_width=True, key=f"{key_prefix}_up3_chart")

    ft_t1, ft_t2 = st.columns(2)
    with ft_t1:
        st.markdown(f"**Who to Foul ({eg_opp_team} On-Court)**")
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
        st.markdown(f"**Who to Sub In for Inbound Safety ({eg_own_team} Bench)**")
        in_cand = ft_ranked["inboundCandidates"].copy()
        if not in_cand.empty:
            st.dataframe(
                in_cand[["playerName", "archetype", "shrunkClutchFtPct", "rawClutchFtPct", "clutchFta", "astPct", "inboundSafetyScore"]].style.format(
                    {"shrunkClutchFtPct": "{:.1%}", "rawClutchFtPct": "{:.1%}", "astPct": "{:.1%}", "inboundSafetyScore": "{:.1f}"}
                ),
                use_container_width=True,
                hide_index=True,
            )

    with st.expander(f"Matched Historical Plays ({len(res['similar_games'])} games)", expanded=False):
        sg = res["similar_games"].copy()
        if not sg.empty:
            sg["Outcome"] = sg["offWon"].map({1: "Won", 0: "Lost"})
            sg["Clock"] = sg["startClock"].map(fmt_clock)
            st.dataframe(sg[["gameId", "season", "offTricode", "defTricode", "Clock", "marginOffStart", "possSeconds", "paceTier", "outcome", "pointsOff", "Outcome"]], use_container_width=True, hide_index=True)


def _render_coach_sideline(eng: dict, active_weights: SubstitutionWeights) -> None:
    """iPad Sideline Coach View: sticky pinned Quarter/Clock bar + 3-second decision cards."""
    rec: EndGameRecommender = eng["rec"]
    meta_df: pd.DataFrame = eng["meta"]
    advisor: SubstitutionAdvisor = eng["advisor"]
    profiles: pd.DataFrame = eng["profiles"]
    h2h_def_cards: pd.DataFrame = eng["h2h_def_cards"]
    clutch_ft_df: pd.DataFrame = eng["clutch_ft"]
    vuln_df: pd.DataFrame = eng["vuln_df"]
    rot_df: pd.DataFrame = eng["rot_df"]

    slate = fetch_live_slate(meta_df)
    if not slate:
        st.warning("Could not load NBA live scoreboard right now.")
        return

    # ------------------------------------------------------------------
    # PINNED STICKY SIDELINE COMMAND BAR (Game, Side, Quarter, Clock)
    # ------------------------------------------------------------------
    with st.container(key="sideline_bar"):
        lc1, lc2, lc3, lc4, lc5 = st.columns([2.2, 0.9, 0.75, 1.15, 0.45])
        game_opts = {g["label"]: g for g in slate}
        sel_game_lbl = lc1.selectbox("Game", list(game_opts.keys()), key="live_game_sel", label_visibility="collapsed")
        sel_g = game_opts[sel_game_lbl]
        coach_side = lc2.radio("Side", ["Home", "Away"], horizontal=True, key="live_side", label_visibility="collapsed")
        q_labels = ["Q1", "Q2", "Q3", "Q4", "OT1"]
        q_map = {"Q1": 1, "Q2": 2, "Q3": 3, "Q4": 4, "OT1": 5}
        default_q_idx = min(max(int(sel_g.get("period") or 4) - 1, 0), 4) if sel_g["gameStatus"] == 2 else 3
        sel_q_lbl = lc3.selectbox("Quarter", q_labels, index=default_q_idx, key="live_quarter", label_visibility="collapsed")
        target_period = q_map[sel_q_lbl]
        max_q_sec = 300 if target_period >= 5 else 720
        clock_stops = list(range(max_q_sec, -1, -30))
        default_clk = 0 if sel_g["gameStatus"] == 2 else (120 if target_period >= 5 else 180)
        sel_clk_sec = lc4.select_slider(
            "Minute Left",
            options=clock_stops,
            value=default_clk,
            format_func=lambda s: f"{sel_q_lbl} • {int(s // 60)}:{int(s % 60):02d}",
            key=f"live_clk_{sel_q_lbl}",
            label_visibility="collapsed",
        )
        if lc5.button("🔄", help="Refresh live feed", key="live_refresh"):
            st.rerun()

        try:
            lst = fetch_live_game_state(
                sel_g["gameId"],
                target_period=target_period,
                target_clock_sec=float(sel_clk_sec),
            )
            fetch_err = None
        except Exception as exc:
            lst = {}
            fetch_err = str(exc)

        if lst:
            h_tri = lst["homeTricode"] or sel_g["homeTricode"]
            a_tri = lst["awayTricode"] or sel_g["awayTricode"]
            own_tri = h_tri if coach_side == "Home" else a_tri
            opp_tri = a_tri if coach_side == "Home" else h_tri
            own_score = lst["scoreHome"] if coach_side == "Home" else lst["scoreAway"]
            opp_score = lst["scoreAway"] if coach_side == "Home" else lst["scoreHome"]
            own_to_rem = int(lst.get("homeTimeoutsRemaining", 4) if coach_side == "Home" else lst.get("awayTimeoutsRemaining", 4))
            opp_to_rem = int(lst.get("awayTimeoutsRemaining", 4) if coach_side == "Home" else lst.get("homeTimeoutsRemaining", 4))
            opp_run = int(lst.get("awayRecentRun", 0) if coach_side == "Home" else lst.get("homeRecentRun", 0))
            margin_str = f"{own_score - opp_score:+d}"
            q_badge = f"Q{lst['period']} • {fmt_clock(lst['clockSec'])}" if lst["period"] <= 4 else f"OT{lst['period']-4} • {fmt_clock(lst['clockSec'])}"
            st.markdown(
                f"""
                <div class="score-strip">
                  <span class="score-pill">🏀 {html.escape(a_tri)} {lst['scoreAway']} – {html.escape(h_tri)} {lst['scoreHome']}</span>
                  <span class="score-pill">🎯 Coaching {html.escape(own_tri)} ({margin_str})</span>
                  <span class="score-pill">⏱️ {html.escape(q_badge)}</span>
                  <span class="score-pill">⏳ {own_to_rem} TO Left | Opp Run: {opp_run}-0</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if fetch_err:
        st.error(f"Live feed temporarily unavailable for {sel_g['gameId']}: {fetch_err}")
        return

    own_on = lst["homeOnIds"] if coach_side == "Home" else lst["awayOnIds"]
    opp_on = lst["awayOnIds"] if coach_side == "Home" else lst["homeOnIds"]
    own_active = lst["homeActiveIds"] if coach_side == "Home" else lst["awayActiveIds"]
    opp_active = lst["awayActiveIds"] if coach_side == "Home" else lst["homeActiveIds"]
    own_inactive = lst["homeInactive"] if coach_side == "Home" else lst["awayInactive"]
    opp_inactive = lst["awayInactive"] if coach_side == "Home" else lst["homeInactive"]
    last_opp_sub = lst["lastSubInAway"] if coach_side == "Home" else lst["lastSubInHome"]
    own_bench_ids = [int(pid) for pid in own_active if int(pid) not in set(own_on)]

    if lst["gameStatus"] == 1 and lst["totalActions"] == 0:
        st.info(f"**{a_tri} @ {h_tri}** has not tipped off yet ({lst['gameStatusText']}). Showing pre-game Physical Mismatch Scout:")
        mm_pre = advisor.find_physical_mismatch_targets("2026-27", own_tri, opp_tri, min_style_sim=0.52, min_height_adv=1.5)
        if not mm_pre.empty:
            st.dataframe(mm_pre[["ownPlayer", "ownHeight", "ownWingspanIn", "ownSpeed", "oppPlayer", "oppHeight", "oppWingspanIn", "oppSpeed", "styleSimilarity", "heightAdvIn", "wingspanAdvIn", "speedDiffMph"]].head(12), use_container_width=True, hide_index=True)
        return

    live_sub = None
    to_trig = None
    atk_alerts: list[dict] = []
    rest_alert: dict = {"alert": False}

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
        atk_alerts = detect_live_attack_alerts(
            own_on_ids=own_on,
            opp_on_ids=opp_on,
            profiles_df=profiles,
            h2h_defender_cards_df=h2h_def_cards,
            own_bench_ids=own_bench_ids,
            season_year="2026-27",
        )
    try:
        rest_alert = check_upcoming_star_rest_window(
            rot_df,
            opp_tri,
            period=lst["period"],
            clock_sec=lst["clockSec"],
            lookahead_sec=120.0,
            season_year="2026-27",
        )
    except ValueError:
        rest_alert = {"alert": False}

    # ------------------------------------------------------------------
    # ABOVE THE FOLD: 3 SIDELINE DECISION CARDS (GLANCEABLE IN 3 SECONDS)
    # ------------------------------------------------------------------
    c1, c2, c3 = st.columns(3)
    with c1:
        if live_sub and not live_sub["topSubInRecommendations"].empty:
            best = live_sub["topSubInRecommendations"].iloc[0]
            sub_tone = "green" if best["estNetSwing100"] >= 1.5 else "blue"
            g_badge = format_guardrail_badge(best)
            st.markdown(
                _sideline_card_html(
                    "1. Next Substitution Call",
                    f"IN: {best['subIn']}  ⇄  OUT: {best['subOut']}",
                    f"Est Swing: {best['estNetSwing100']:+.2f} Net/100 • Hydration {best['subOutGatorade']:.0f} → {best['subInGatorade']:.0f} • {g_badge}",
                    tone=sub_tone,
                ),
                unsafe_allow_html=True,
            )
        else:
            st.markdown(_sideline_card_html("1. Next Substitution Call", "Waiting for 5v5 Lock", f"Detected {len(own_on)}v{len(opp_on)} active players at {q_badge}.", tone="amber"), unsafe_allow_html=True)

    with c2:
        if to_trig and to_trig["shouldCallTimeout"]:
            st.markdown(
                _sideline_card_html(
                    f"2. Hydration Timeout ({to_trig['urgency']})",
                    f"CALL TIMEOUT — Reset +{to_trig['estimatedHydrationGain']:.0f} Hydration",
                    f"{to_trig['rationale']} (Avg Hydration {to_trig['avgHydration']:.1f} | Opp Run {opp_run}-0)",
                    tone="red" if to_trig["urgency"] == "HIGH" else "amber",
                ),
                unsafe_allow_html=True,
            )
        elif atk_alerts:
            top_a = atk_alerts[0]
            st.markdown(
                _sideline_card_html(
                    "2. Live Matchup & Timeout Radar",
                    f"ATTACK: {top_a['attackerName']} vs {top_a['defenderName']}",
                    f"{top_a['heightDeltaIn']:+.1f}\" size edge ({top_a['expectedEfgBoost']:+.1%} eFG%, {top_a['expectedPts100Boost']:+.1f} Pts/100) | No TO needed.",
                    tone="green",
                ),
                unsafe_allow_html=True,
            )
        elif rest_alert.get("alert"):
            st.markdown(
                _sideline_card_html(
                    "2. Opponent Star-Rest Alert",
                    "Pre-Stage Fresh Scorers",
                    rest_alert.get("alertMessage", ""),
                    tone="amber",
                ),
                unsafe_allow_html=True,
            )
        else:
            avg_h = to_trig["avgHydration"] if to_trig else 80.0
            st.markdown(
                _sideline_card_html(
                    "2. Live Timeout & Matchup Radar",
                    "Hold Timeouts — Lineup Fresh",
                    f"5-Man Hydration Sponsor Avg: {avg_h:.1f} | Opp Run: {opp_run}-0 | {own_to_rem} TO left.",
                    tone="blue",
                ),
                unsafe_allow_html=True,
            )

    is_clutch_window = (lst["period"] == 4 and lst["clockSec"] <= 300.0) or lst["period"] >= 5
    with c3:
        if is_clutch_window:
            poss_is_home = lst["possessionTeamId"] == lst["homeTeamId"]
            off_is_home = poss_is_home if lst["possessionTeamId"] in (lst["homeTeamId"], lst["awayTeamId"]) else (coach_side == "Home")
            m_eg = (lst["scoreHome"] - lst["scoreAway"]) if off_is_home else (lst["scoreAway"] - lst["scoreHome"])
            eg_res = rec.evaluate_strategies(
                start_clock=max(2.0, lst["clockSec"]),
                margin_off=m_eg,
                is_ot=int(lst["period"] >= 5),
                is_home_off=int(off_is_home),
                def_in_bonus=lst["homeInBonus"] if off_is_home else lst["awayInBonus"],
                top_k=80,
            )
            top_eg = eg_res["top_recommendation"] or {}
            ft_live = rank_foul_targets_and_inbounders(
                clutch_ft_df, opp_on_ids=opp_on, own_bench_ids=own_bench_ids, season_year="2026-27", own_on_ids=own_on
            )
            bt = ft_live.get("bestFoulTarget") or {}
            bi = ft_live.get("bestInbounder") or {}
            own_margin = own_score - opp_score
            foul_headline = f"Pace: {top_eg.get('paceTier', 'Balanced')} ({top_eg.get('expectedWPDelta', 0.0):+.1%} ΔWP)"
            if own_margin == 3 and lst["clockSec"] <= 24.0 and opp_on:
                opp_fts = ft_live["foulTargets"]["shrunkClutchFtPct"].tolist() if not ft_live["foulTargets"].empty else [0.78]
                u3 = evaluate_foul_up_3(rec, max(1.0, lst["clockSec"]), opp_ft_pct=float(np.mean(opp_fts)), opp_timeouts_left=opp_to_rem)
                foul_headline = f"Up 3 Call: {u3['recommendation'].replace('_', ' ')} ({u3['wpDelta']:+.1%} WP)"
            elif own_margin < 0 and lst["clockSec"] <= 60.0 and opp_on:
                opp_fts = ft_live["foulTargets"]["shrunkClutchFtPct"].tolist() if not ft_live["foulTargets"].empty else [0.78]
                opp_in_bon = bool(lst["awayInBonus"] if coach_side == "Home" else lst["homeInBonus"])
                trc = evaluate_trailing_foul_strategy(rec, max(2.0, lst["clockSec"]), own_margin, opp_in_bonus=opp_in_bon, timeouts_left=own_to_rem, opp_on_ft_pct=opp_fts, include_boundary_analysis=False)
                foul_headline = f"Trailing Call: {trc['recommendation'].replace('_', ' ')} ({trc['wpDelta']:+.1%} WP)"
            st.markdown(
                _sideline_card_html(
                    "3. End-Game Last-5:00 Call",
                    foul_headline,
                    f"Model WP: {eg_res['model_wp']:.1%} • Foul Target: {bt.get('playerName', 'N/A')} ({bt.get('shrunkClutchFtPct', 0.0):.0%}) • Safe Inbound: {bi.get('playerName', 'N/A')}",
                    tone="amber",
                ),
                unsafe_allow_html=True,
            )
        else:
            lctx = live_sub["context"] if live_sub else {}
            if lctx.get("isStarRestingWindow"):
                headline_3 = f"{opp_tri} Resting Stars Now"
                body_3 = f"Resting: {', '.join(lctx.get('oppStarsResting', []))}. Attack non-star unit ({lctx.get('oppAvgNet', 0.0):+.1f} NetRtg)."
                tone_3 = "green"
            else:
                headline_3 = f"Pre-Clutch Control ({own_tri})"
                body_3 = (
                    f"Balance: {lctx.get('ownRimProtectorsOn', 0)} Rim | {lctx.get('ownShootersOn', 0)} 3PT. "
                    + (rest_alert.get("alertMessage") or f"Last-5:00 Co-Pilot unlocks automatically at Q4 5:00.")
                )
                tone_3 = "blue"
            st.markdown(_sideline_card_html("3. Rotation & Clutch Status", headline_3, body_3, tone=tone_3), unsafe_allow_html=True)

    # ------------------------------------------------------------------
    # BELOW THE FOLD: FOCUSED 4-PILL DRILL-DOWNS (ONE SECTION AT A TIME)
    # ------------------------------------------------------------------
    coach_view = st.pills(
        "Sideline Detail View",
        [
            "On-Court 5v5 & Subs",
            "Matchup Alerts & Rotation Windows",
            "End-Game & Foul Co-Pilot",
            "Opponent Scouting Card",
        ],
        default="On-Court 5v5 & Subs",
        key="coach_detail_pill",
    )

    if coach_view == "On-Court 5v5 & Subs":
        if live_sub:
            lctx = live_sub["context"]
            lc_l, lc_r = st.columns(2)
            with lc_l:
                st.markdown(f"**{own_tri} 5 On Court** ({lctx.get('ownRimProtectorsOn', 0)} Rim | {lctx.get('ownShootersOn', 0)} 3PT)")
                loo = live_sub["ownOnCourt"].copy()
                loo["Hydration Sponsor"] = loo["gatoradeScore"].map(gatorade_badge)
                loo["Ht"] = loo["heightInches"].map(format_height)
                st.dataframe(loo[["playerName", "archetype", "Hydration Sponsor", "contMin", "fouls", "Ht", "wingspanInches"]], use_container_width=True, hide_index=True)
            with lc_r:
                st.markdown(f"**{opp_tri} 5 On Court**")
                lpo = live_sub["oppOnCourt"].copy()
                lpo["Hydration Sponsor"] = lpo["gatoradeScore"].map(gatorade_badge)
                lpo["Ht"] = lpo["heightInches"].map(format_height)
                st.dataframe(lpo[["playerName", "archetype", "Hydration Sponsor", "contMin", "fouls", "Ht", "wingspanInches"]], use_container_width=True, hide_index=True)

            st.markdown("**Top Active Bench Substitutions (Lineup Guardrails Enforced)**")
            l_top = live_sub["topSubInRecommendations"].copy()
            if not l_top.empty:
                l_top["Guardrails"] = l_top.apply(format_guardrail_badge, axis=1)
                disp_lt = l_top[["subIn", "subInGatorade", "subOut", "subOutGatorade", "estNetSwing100", "Guardrails", "rationale"]].head(6).copy()
                disp_lt.columns = ["Sub In", "In Hydration", "Sub Out", "Out Hydration", "Est Net Swing/100", "Guardrails", "Rationale"]
                st.dataframe(disp_lt, use_container_width=True, hide_index=True)
        else:
            st.info(f"Waiting for 5v5 lineup lock ({len(own_on)} vs {len(opp_on)} active players).")

        with st.expander("Inactive / Out Players Filtered", expanded=False):
            in_c1, in_c2 = st.columns(2)
            in_c1.write(f"**{own_tri} Out:**", [f"{x['name']} ({x['reason']})" for x in own_inactive] or ["None"])
            in_c2.write(f"**{opp_tri} Out:**", [f"{x['name']} ({x['reason']})" for x in opp_inactive] or ["None"])

        with st.expander("Manual Lineup Sandbox (Test Any Custom 5v5 Swap)", expanded=False):
            teams_avail = sorted(profiles[profiles["seasonYear"] == "2026-27"]["teamTricode"].dropna().unique().tolist())
            sb1, sb2, sb3 = st.columns(3)
            sb_own = sb1.selectbox("Your Team", teams_avail, index=teams_avail.index(own_tri) if own_tri in teams_avail else 0, key="sb_own")
            sb_opp = sb2.selectbox("Opponent", teams_avail, index=teams_avail.index(opp_tri) if opp_tri in teams_avail else 0, key="sb_opp")
            sb_per = sb3.selectbox("Quarter", [1, 2, 3, 4], index=min(max(lst["period"] - 1, 0), 3), key="sb_per")
            sb_own_r = advisor.get_team_roster("2026-27", sb_own, rotation_only=True)
            sb_opp_r = advisor.get_team_roster("2026-27", sb_opp, rotation_only=True)
            sb_own_map = {int(r["playerId"]): f"{r['playerName']} ({r['archetype']})" for _, r in sb_own_r.iterrows()}
            sb_opp_map = {int(r["playerId"]): f"{r['playerName']} ({r['archetype']})" for _, r in sb_opp_r.iterrows()}
            s_l, s_r = st.columns(2)
            sb_own_5 = s_l.multiselect(f"{sb_own} 5 On Court", list(sb_own_map.keys()), default=list(sb_own_map.keys())[:5], format_func=lambda p: sb_own_map[p], max_selections=5, key="sb_own5")
            sb_opp_5 = s_r.multiselect(f"{sb_opp} 5 On Court", list(sb_opp_map.keys()), default=list(sb_opp_map.keys())[:5], format_func=lambda p: sb_opp_map[p], max_selections=5, key="sb_opp5")
            if len(sb_own_5) == 5 and len(sb_opp_5) == 5:
                sb_res = advisor.recommend_substitutions("2026-27", sb_own, sb_opp, sb_own_5, sb_opp_5, game_period=sb_per, weights=active_weights)
                sb_df = sb_res["topSubInRecommendations"].copy()
                if not sb_df.empty:
                    sb_df["Guardrails"] = sb_df.apply(format_guardrail_badge, axis=1)
                    st.dataframe(sb_df[["subIn", "subOut", "estNetSwing100", "Guardrails", "rationale"]].head(6), use_container_width=True, hide_index=True)

    elif coach_view == "Matchup Alerts & Rotation Windows":
        if atk_alerts:
            st.markdown(f"#### ⚔️ Live Attack Matchup Alerts ({own_tri} vs {opp_tri} On-Court Defenders)")
            atk_df = pd.DataFrame(atk_alerts)[
                ["attackerName", "attackerHeight", "attackerOnCourt", "defenderName", "defenderHeight", "heightDeltaIn", "expectedEfgBoost", "expectedPts100Boost", "reason"]
            ].copy()
            atk_df.columns = ["Attacker", "Ht", "On Court", "Vulnerable Defender", "Def Ht", "Ht Δ (in)", "Exp eFG% Boost", "Exp Pts/100 Boost", "Matchup Note"]
            st.dataframe(atk_df, use_container_width=True, hide_index=True)
        else:
            st.info(f"No high-severity perimeter defender size vulnerabilities detected on {opp_tri}'s current 5.")

        st.markdown("---")
        try:
            render_opponent_rotation_timeline(rot_df, opp_tri, season_year="2026-27", key_prefix="sideline_rot")
            if rest_alert.get("alert"):
                st.warning(f"📅 **Pre-Staging Alert:** {rest_alert['alertMessage']}")
            elif rest_alert.get("alertMessage"):
                st.info(f"📅 {rest_alert['alertMessage']}")
        except ValueError as exc:
            st.info(f"Rotation timeline unavailable: {exc}")

    elif coach_view == "End-Game & Foul Co-Pilot":
        poss_is_home = lst["possessionTeamId"] == lst["homeTeamId"]
        off_is_home = poss_is_home if lst["possessionTeamId"] in (lst["homeTeamId"], lst["awayTeamId"]) else (coach_side == "Home")
        m_eg = (lst["scoreHome"] - lst["scoreAway"]) if off_is_home else (lst["scoreAway"] - lst["scoreHome"])
        opp_in_bon = int(lst["awayInBonus"] if coach_side == "Home" else lst["homeInBonus"])
        _render_endgame_copilot_block(
            eng=eng,
            own_tri_default=own_tri,
            opp_tri_default=opp_tri,
            default_clock=float(lst["clockSec"]),
            default_margin=int(m_eg),
            default_ot=int(lst["period"] >= 5),
            default_bonus=opp_in_bon,
            own_on_ids_init=own_on,
            opp_on_ids_init=opp_on,
            is_home_default=(coach_side == "Home"),
            own_to_default=own_to_rem,
            opp_to_default=opp_to_rem,
            key_prefix="sideline_eg",
        )

    elif coach_view == "Opponent Scouting Card":
        sc1, sc2 = st.columns([1.4, 1.0])
        sc_season = sc2.selectbox("Season Scope", ["ALL", "2026-27", "2025-26", "2024-25", "2023-24"], index=0, key="side_sc_season")
        all_sc_teams = sorted(vuln_df[vuln_df["seasonYear"] == sc_season]["teamTricode"].dropna().unique().tolist())
        sc_opp = sc1.selectbox("Opponent Team", all_sc_teams, index=all_sc_teams.index(opp_tri) if opp_tri in all_sc_teams else 0, key="side_sc_opp")
        render_opponent_vulnerability_card(vuln_df, sc_opp, season_year=sc_season)
        vuln_slice = vuln_df[vuln_df["seasonYear"] == sc_season].sort_values("vulnerabilityScore", ascending=True).copy()
        if not vuln_slice.empty:
            vuln_slice["highlight"] = np.where(vuln_slice["teamTricode"] == sc_opp, sc_opp, "Other Teams")
            fig_vuln = px.bar(
                vuln_slice,
                x="vulnerabilityScore",
                y="teamTricode",
                color="highlight",
                orientation="h",
                hover_data=["lateTovRate", "oppLate3pPctAllowed", "oppLateRimPctAllowed", "shrunkLeadBlownRate", "primaryAttackTactic"],
                title=f"League Late-Game Comeback Vulnerability ({sc_season}) — Highlighting {sc_opp}",
                labels={"vulnerabilityScore": "Vulnerability Score (0–100)", "teamTricode": "Team"},
            )
            fig_vuln.update_layout(height=420, showlegend=False, margin=dict(l=10, r=10, t=35, b=10))
            st.plotly_chart(fig_vuln, use_container_width=True, key="side_vuln_chart")


def _render_gm_war_room(eng: dict) -> None:
    """Front Office (GM) War Room: Roster Stress Test, Trade Fit Simulator & Specialist Finder."""
    profiles: pd.DataFrame = eng["profiles"]
    resilience: pd.DataFrame = eng["resilience"]
    clutch_ft_df: pd.DataFrame = eng["clutch_ft"]
    h2h_def_cards: pd.DataFrame = eng["h2h_def_cards"]
    h2h_off_cards: pd.DataFrame = eng["h2h_off_cards"]
    vuln_df: pd.DataFrame = eng["vuln_df"]
    rot_df: pd.DataFrame = eng["rot_df"]

    st.caption("Evaluate whether your 15-man roster survives **April–June playoffs**: Closing-5 guardrails, H2H playoff huntability, and trade/FA upgrades.")

    gm_view = st.pills(
        "Front Office Tool",
        ["Closing-5 Roster Stress Test", "Trade & FA Fit Simulator", "Undervalued Specialist Finder"],
        default="Closing-5 Roster Stress Test",
        key="gm_pill",
    )

    if gm_view == "Closing-5 Roster Stress Test":
        g1, g2, g3 = st.columns([1.0, 1.0, 1.0])
        gm_season = g1.selectbox("Roster Season", ["2026-27", "2025-26"], index=0, key="gm_audit_season")
        teams_avail = sorted(profiles[profiles["seasonYear"] == gm_season]["teamTricode"].dropna().unique().tolist())
        gm_team = g2.selectbox("Select Franchise", teams_avail, index=teams_avail.index("OKC") if "OKC" in teams_avail else 0, key="gm_audit_team")
        top_n_rot = g3.slider("Top Rotation Depth", 7, 10, 9, 1, key="gm_rot_n")

        audit = audit_team_roster(
            gm_team,
            gm_season,
            profiles,
            clutch_ft_df,
            resilience,
            h2h_def_cards,
            vuln_df=vuln_df,
            rot_df=rot_df,
            top_n_rotation=top_n_rot,
        )

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Viable Balanced Closing 5s", f"{audit['viableBalancedCount']} / {audit['totalCombos']}", "Pass Rim + 3PT + ≥72% FT")
        k2.metric("Rotation Rim Protectors", str(audit["rimProtectorCount"]), "Need ≥1 to close")
        k3.metric("Rotation 3PT Shooters", str(audit["shooterCount"]), "Need ≥3 to space")
        k4.metric("Clutch FT Liabilities (<72%)", str(audit["ftLiabilityCount"]), "Intentional-foul targets")
        k5.metric("Non-Star NetRtg Gap", f"{audit['nonStarNetRatingGap']:+.1f}", "Bench minutes vs. stars")

        for diag in audit["gmDiagnoses"]:
            if "Defect" in diag or "Gap" in diag or "Bleeding" in diag:
                st.warning(f"🏢 **GM Diagnosis:** {diag}")
            elif "Hunt Risk" in diag:
                st.info(f"🎯 **Playoff Scouting Note:** {diag}")
            else:
                st.success(f"✅ **Roster Check:** {diag}")

        c_l, c_r = st.columns([1.25, 1.0])
        with c_l:
            st.markdown(f"#### Top Closing 5-Man Lineups ({gm_team})")
            cdf = audit["combosDf"].copy()
            if not cdf.empty:
                st.dataframe(
                    cdf[["lineupNames", "avgShrunkNetRtg", "rimProtectors", "shooters", "minClutchFtPct", "huntedDefenders", "isFullyBalanced", "closingScore"]]
                    .head(12)
                    .style.format({"avgShrunkNetRtg": "{:+.2f}", "minClutchFtPct": "{:.1%}", "closingScore": "{:+.2f}"}),
                    use_container_width=True,
                    hide_index=True,
                )
        with c_r:
            st.markdown(f"#### Playoff Huntability Exposure ({gm_team})")
            hdf = audit["huntedPlayersDf"].copy()
            if not hdf.empty:
                hdf["Ht"] = hdf["heightInches"].map(format_height)
                st.dataframe(
                    hdf[["playerName", "Ht", "wingspanInches", "vsTallerFGA", "vsTallerEfgDelta", "vsTallerPts100Delta"]].style.format(
                        {"vsTallerEfgDelta": "{:+.1%}", "vsTallerPts100Delta": "{:+.1f}"}
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.success(f"Zero rotation players on {gm_team} show heavy H2H hunting bleed (≥+2.5% eFG vs taller scorers).")

        with st.expander(f"Full Top-{top_n_rot} Rotation Audit Table ({gm_team})", expanded=False):
            radf = audit["rosterAuditDf"].copy()
            radf["Ht"] = radf["heightInches"].map(format_height)
            st.dataframe(
                radf[["playerName", "archetype", "minPerGame", "shrunkNetRating", "isRimProtector", "isPerimeterShooter", "shrunkClutchFtPct", "staminaResilience", "isPlayoffHunted", "Ht", "wingspanInches"]].style.format(
                    {"minPerGame": "{:.1f}", "shrunkNetRating": "{:+.1f}", "shrunkClutchFtPct": "{:.1%}", "staminaResilience": "{:+.2f}"}
                ),
                use_container_width=True,
                hide_index=True,
            )

    elif gm_view == "Trade & FA Fit Simulator":
        t1, t2, t3, t4 = st.columns([0.8, 0.9, 1.15, 1.15])
        tr_season = t1.selectbox("Season", ["2026-27", "2025-26"], index=0, key="tr_sim_season")
        teams_avail = sorted(profiles[profiles["seasonYear"] == tr_season]["teamTricode"].dropna().unique().tolist())
        own_t = t2.selectbox("Your Franchise", teams_avail, index=teams_avail.index("LAL") if "LAL" in teams_avail else 0, key="tr_sim_own")

        own_rot_df = profiles[(profiles["seasonYear"] == tr_season) & (profiles["teamTricode"] == own_t) & (profiles["isRotation"] == True)].sort_values("minPerGame", ascending=False)
        if len(own_rot_df) < 5:
            own_rot_df = profiles[(profiles["seasonYear"] == tr_season) & (profiles["teamTricode"] == own_t)].sort_values("minPerGame", ascending=False)
        out_map = {int(r["playerId"]): f"{r['playerName']} ({r['archetype']}, {r['minPerGame']:.1f}m)" for _, r in own_rot_df.head(9).iterrows()}
        out_pid = t3.selectbox("Outgoing Player", list(out_map.keys()), format_func=lambda p: out_map[p], key="tr_sim_out")

        ext_pool = profiles[(profiles["seasonYear"] == tr_season) & (profiles["teamTricode"] != own_t) & (profiles["minPerGame"] >= 14.0)].sort_values("shrunkNetRating", ascending=False)
        in_map = {int(r["playerId"]): f"{r['playerName']} ({r['teamTricode']} • {r['archetype']}, {r['shrunkNetRating']:+.1f} Net)" for _, r in ext_pool.iterrows()}
        in_pid = t4.selectbox("Incoming Trade / FA Target", list(in_map.keys()), format_func=lambda p: in_map[p], key="tr_sim_in")

        rivals_sel = st.multiselect(
            "Stress-Test Against Conference Rivals",
            options=[t for t in teams_avail if t != own_t],
            default=[t for t in ["OKC", "BOS", "CLE", "DEN"] if t in teams_avail and t != own_t][:4],
            key="tr_sim_rivals",
        )

        sim = simulate_roster_swap(
            own_team=own_t,
            out_player_id=out_pid,
            in_player_id=in_pid,
            season_year=tr_season,
            profiles_df=profiles,
            clutch_ft_df=clutch_ft_df,
            resilience_df=resilience,
            h2h_def_cards_df=h2h_def_cards,
            h2h_off_cards_df=h2h_off_cards,
            vuln_df=vuln_df,
            rot_df=rot_df,
            rival_teams=rivals_sel,
        )

        s1, s2, s3, s4, s5 = st.columns(5)
        s1.metric("Best Closing Score Δ", f"{sim['closingScoreDelta']:+.2f}", "Rim+3PT+FT adjusted")
        s2.metric("Viable Balanced 5s Δ", f"{sim['viableBalancedDelta']:+d}", f"{sim['beforeAudit']['viableBalancedCount']} → {sim['afterAudit']['viableBalancedCount']} combos")
        s3.metric("Player NetRtg Δ", f"{sim['netRtgDelta']:+.2f}", f"{sim['outPlayer']['playerName'].split()[-1]} → {sim['inPlayer']['playerName'].split()[-1]}")
        s4.metric("Stamina Resilience Δ", f"{sim['resilienceDelta']:+.2f}", "Late-game fatigue hold")
        s5.metric("Clutch FT% Δ", f"{sim['clutchFtDelta']:+.1%}", f"{sim['outPlayer']['shrunkClutchFtPct']:.1%} → {sim['inPlayer']['shrunkClutchFtPct']:.1%}")

        if sim["guardrailRepaired"]:
            st.success(f"🎉 **Guardrail Repair:** Adding **{sim['inPlayer']['playerName']}** unlocks balanced closing lineups for **{own_t}** where none previously passed all 3 guardrails!")

        fit_df = sim["contenderFitDf"]
        if not fit_df.empty:
            st.markdown("#### Contender Playoff Matchup Impact")
            st.dataframe(fit_df, use_container_width=True, hide_index=True)

    elif gm_view == "Undervalued Specialist Finder":
        sp1, sp2, sp3, sp4 = st.columns(4)
        sp_season = sp1.selectbox("Season", ["2026-27", "2025-26"], index=0, key="sp_season")
        sp_cat = sp2.selectbox(
            "Specialist Archetype",
            ["ALL", "STAMINA_WORKHORSES", "LENGTH_OUTLIERS", "CLOSING_3D_FT"],
            format_func=lambda c: {
                "ALL": "All-Around Undervalued Gems",
                "STAMINA_WORKHORSES": "Stamina Workhorses (No Fatigue Fade)",
                "LENGTH_OUTLIERS": "Length-for-Archetype Outliers (Not Slower)",
                "CLOSING_3D_FT": "Un-Hackable Closing 3&D Shooters",
            }[c],
            key="sp_cat",
        )
        teams_avail = ["None"] + sorted(profiles[profiles["seasonYear"] == sp_season]["teamTricode"].dropna().unique().tolist())
        sp_excl = sp3.selectbox("Exclude Own Team", teams_avail, index=0, key="sp_excl")
        sp_mpg = sp4.slider("Role Minutes/Game Band", 8.0, 38.0, (14.0, 30.0), 1.0, key="sp_mpg")

        sp_df = find_gm_specialists(
            season_year=sp_season,
            profiles_df=profiles,
            clutch_ft_df=clutch_ft_df,
            resilience_df=resilience,
            h2h_def_cards_df=h2h_def_cards,
            h2h_off_cards_df=h2h_off_cards,
            category=sp_cat,
            exclude_team=None if sp_excl == "None" else sp_excl,
            min_mpg=float(sp_mpg[0]),
            max_mpg=float(sp_mpg[1]),
            top_n=25,
        )
        if not sp_df.empty:
            sp_df["Ht"] = sp_df["heightInches"].map(format_height)
            cols = [
                "playerName", "teamTricode", "archetype", "minPerGame", "shrunkNetRating",
                "staminaResilience", "shrunkClutchFtPct", "fg3aShare",
                "Ht", "heightVsPeerIn", "wingspanVsPeerIn", "speedVsPeerMph", "isPlayoffHunted",
            ]
            st.dataframe(
                sp_df[cols].style.format({
                    "minPerGame": "{:.1f}",
                    "shrunkNetRating": "{:+.1f}",
                    "staminaResilience": "{:+.2f}",
                    "shrunkClutchFtPct": "{:.1%}",
                    "fg3aShare": "{:.0%}",
                    "heightVsPeerIn": "{:+.1f}\"",
                    "wingspanVsPeerIn": "{:+.1f}\"",
                    "speedVsPeerMph": "{:+.2f}",
                }),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No players matched those filters — try widening the Minutes/Game band.")


def _render_validation_lab(eng: dict) -> None:
    """Competition Evidence & Research Appendix Lab (6 clean sub-views)."""
    rec: EndGameRecommender = eng["rec"]
    meta_df: pd.DataFrame = eng["meta"]
    eval_summary: dict = eng["eval_summary"]
    advisor: SubstitutionAdvisor = eng["advisor"]
    profiles: pd.DataFrame = eng["profiles"]
    star_off: pd.DataFrame = eng["star_off"]
    p_fat_sum: pd.DataFrame = eng["p_fat_sum"]
    p_fat_curves: pd.DataFrame = eng["p_fat_curves"]
    h2h_pairs: pd.DataFrame = eng["h2h_pairs"]
    h2h_findings: dict = eng["h2h_findings"]
    gat_val: dict = eng["gat_val"]
    sub_bt: dict = eng["sub_bt"]

    lab_view = st.pills(
        "Research & Model Validation Module",
        [
            "Player Fatigue Curves",
            "1v1 H2H Tracking (3.71M)",
            "Physical Mismatch Scout",
            "Hydration Sponsor & Star-Off Proof",
            "Comeback & Pace Landscape",
            "2026–27 Replay & Benchmarks",
        ],
        default="Player Fatigue Curves",
        key="lab_pill",
    )

    if lab_view == "Player Fatigue Curves":
        qual_pool = p_fat_sum[p_fat_sum["qualifiedOutlierPool"]].copy()
        pf_c1, pf_c2, pf_c3 = st.columns([1.4, 1.0, 1.0])
        p_opts = {
            f"{r['playerName']} ({r['teamTricode']}, {r['fatigueOutlierType']}) — {int(r['totalFGA'])} FGA": int(r["playerId"])
            for _, r in p_fat_sum.iterrows()
        }
        sel_p_label = pf_c1.selectbox("Inspect Player Curve", list(p_opts.keys()), index=0, key="pf_sel_p")
        sel_pid = p_opts[sel_p_label]
        curve_choice = pf_c2.radio(
            "X-Axis Time Metric",
            ["continuous_min", "cumulative_min", "gatorade_tier"],
            format_func=lambda x: {"continuous_min": "Continuous Min", "cumulative_min": "Cumulative Min", "gatorade_tier": "Hydration Tier"}[x],
            horizontal=True,
            key="pf_curve_type",
        )
        outlier_filter = pf_c3.selectbox(
            "Outlier Pool Filter",
            ["All Qualified (≥450 FGA)", "Heavy-Fade Outlier (Sub Early)", "Ironman Outlier (Thrives Late)", "Bench-Bounce Outlier (Needs 6m+ Rest)", "Jumper-Drift Outlier (Stops Driving)"],
            key="pf_out_filter",
        )
        p_row = p_fat_sum[p_fat_sum["playerId"] == sel_pid].iloc[0]
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Outlier Type", p_row["fatigueOutlierType"].split(" (")[0], f"Rec Max Stint: {p_row['recMaxContMin']:.0f}m")
        m2.metric("Base eFG%", f"{p_row['baseEFG']:.1%}", f"{int(p_row['totalFGA'])} FGA")
        fv_t = p_row["tiredVsFreshEFG"]
        m3.metric("Fatigued vs Fresh", f"{fv_t:+.1%}" if pd.notna(fv_t) else "N/A", f"Tired FGA: {int(p_row['tiredFGA'])}")
        bb_v = p_row["benchBounceEFG"]
        m4.metric("Bench Bounce (6m+)", f"{bb_v:+.1%}" if pd.notna(bb_v) else "N/A")
        nd_v = p_row["tiredVsFreshNet100"]
        m5.metric("NetRtg Δ", f"{nd_v:+.1f}" if pd.notna(nd_v) else "N/A", "Per 100 poss")

        pc_sub = p_fat_curves[(p_fat_curves["playerId"] == sel_pid) & (p_fat_curves["curveType"] == curve_choice)].copy()
        pc1, pc2 = st.columns(2)
        with pc1:
            if not pc_sub.empty:
                fig_pc = go.Figure()
                fig_pc.add_trace(go.Bar(x=pc_sub["bucket"], y=pc_sub["efg"], name="eFG%", text=pc_sub["efg"].map(lambda v: f"{v:.1%}")))
                fig_pc.add_hline(y=float(p_row["baseEFG"]), line_dash="dash", line_color="orange")
                fig_pc.update_layout(title=f"{p_row['playerName']}: eFG% by {curve_choice}", yaxis_tickformat=".1%", height=330)
                st.plotly_chart(fig_pc, use_container_width=True)
        with pc2:
            if not pc_sub.empty:
                fig_sr = go.Figure()
                fig_sr.add_trace(go.Scatter(x=pc_sub["bucket"], y=pc_sub["threeShare"], mode="lines+markers", name="3PA Share"))
                fig_sr.add_trace(go.Scatter(x=pc_sub["bucket"], y=pc_sub["rimShare"], mode="lines+markers", name="Rim Share"))
                fig_sr.update_layout(title=f"{p_row['playerName']}: Shot Drift (3PT vs Rim)", yaxis_tickformat=".0%", height=330)
                st.plotly_chart(fig_sr, use_container_width=True)

        tbl_pool = qual_pool if outlier_filter == "All Qualified (≥450 FGA)" else qual_pool[qual_pool["fatigueOutlierType"] == outlier_filter]
        sort_asc = "Heavy-Fade" in outlier_filter
        tbl_disp = tbl_pool.sort_values("shrunkTiredVsFreshEFG", ascending=sort_asc)[
            ["playerName", "teamTricode", "age", "fatigueOutlierType", "totalFGA", "freshEFG", "tiredEFG", "shrunkTiredVsFreshEFG", "shrunkBenchBounceEFG", "recMaxContMin"]
        ].head(25)
        st.dataframe(tbl_disp.style.format({"freshEFG": "{:.1%}", "tiredEFG": "{:.1%}", "shrunkTiredVsFreshEFG": "{:+.1%}", "shrunkBenchBounceEFG": "{:+.1%}", "recMaxContMin": "{:.0f}m"}), use_container_width=True, hide_index=True)

    elif lab_view == "1v1 H2H Tracking (3.71M)":
        st_1v1 = pd.DataFrame(h2h_findings["same_type_length_speed_1v1"])
        h_1v1 = pd.DataFrame(h2h_findings["height_1v1_outcomes"])
        w_1v1 = pd.DataFrame(h2h_findings["wingspan_1v1_outcomes"])

        c_h1, c_h2 = st.columns(2)
        with c_h1:
            fig_st1 = px.bar(st_1v1, x="bucket", y="pts100VsOffBase", color="bucket", text=st_1v1["pts100VsOffBase"].map(lambda v: f"{v:+.2f}"), title="Same-Type 1v1: Pts/100 Allowed vs. Offender Baseline")
            fig_st1.update_layout(showlegend=False, height=330)
            st.plotly_chart(fig_st1, use_container_width=True)
        with c_h2:
            dim_choice = st.radio("Differential", ["Height (Def - Off)", "Wingspan (Def - Off)"], horizontal=True, key="h2h_dim")
            dim_df = h_1v1 if "Height" in dim_choice else w_1v1
            fig_hw = px.bar(dim_df, x="bucket", y="ptsPer100Poss", text=dim_df["ptsPer100Poss"].map(lambda v: f"{v:.1f}"), title=f"1v1 Pts/100 by {dim_choice}")
            fig_hw.update_layout(height=330)
            st.plotly_chart(fig_hw, use_container_width=True)

        hl1, hl2, hl3 = st.columns([1.0, 1.2, 1.0])
        mode_1v1 = hl1.radio("Lookup Focus", ["By Defender", "By Offensive Scorer"], horizontal=True, key="h2h_mode")
        if mode_1v1 == "By Defender":
            names_list = sorted(h2h_pairs["def_playerName"].dropna().unique().tolist())
            sel_name = hl2.selectbox("Defender", names_list, index=names_list.index("Luguentz Dort") if "Luguentz Dort" in names_list else 0, key="h2h_p_sel")
            min_poss = hl3.slider("Min Poss", 15, 150, 35, 5, key="h2h_min_poss")
            sub_1v1 = h2h_pairs[(h2h_pairs["def_playerName"] == sel_name) & (h2h_pairs["partialPoss"] >= min_poss)].sort_values("partialPoss", ascending=False)
            cols_show = ["off_playerName", "off_teamTricode", "defHeightAdvIn", "defWingspanAdvIn", "partialPoss", "ptsPer100Poss", "efgPct", "blk", "tov"]
            rename_map = {"off_playerName": "Offender", "off_teamTricode": "Team", "defHeightAdvIn": "Ht Edge", "defWingspanAdvIn": "WS Edge", "partialPoss": "Poss", "ptsPer100Poss": "Pts/100", "efgPct": "eFG%", "blk": "BLK", "tov": "TOV"}
        else:
            names_list = sorted(h2h_pairs["off_playerName"].dropna().unique().tolist())
            sel_name = hl2.selectbox("Offensive Scorer", names_list, index=names_list.index("Shai Gilgeous-Alexander") if "Shai Gilgeous-Alexander" in names_list else 0, key="h2h_p_sel")
            min_poss = hl3.slider("Min Poss", 15, 150, 35, 5, key="h2h_min_poss")
            sub_1v1 = h2h_pairs[(h2h_pairs["off_playerName"] == sel_name) & (h2h_pairs["partialPoss"] >= min_poss)].sort_values("ptsPer100Poss", ascending=False)
            cols_show = ["def_playerName", "def_teamTricode", "defHeightAdvIn", "defWingspanAdvIn", "partialPoss", "ptsPer100Poss", "efgPct", "blk", "tov"]
            rename_map = {"def_playerName": "Defender", "def_teamTricode": "Team", "defHeightAdvIn": "Ht Edge", "defWingspanAdvIn": "WS Edge", "partialPoss": "Poss", "ptsPer100Poss": "Pts/100", "efgPct": "eFG%", "blk": "BLK", "tov": "TOV"}
        if not sub_1v1.empty:
            st.dataframe(sub_1v1[cols_show].head(25).rename(columns=rename_map).style.format({"Ht Edge": "{:+.1f}\"", "WS Edge": "{:+.1f}\"", "Poss": "{:.0f}", "Pts/100": "{:.1f}", "eFG%": "{:.1%}"}), use_container_width=True, hide_index=True)

    elif lab_view == "Physical Mismatch Scout":
        m1, m2, m3, m4, m5 = st.columns(5)
        mm_season = m1.selectbox("Season", ["2026-27", "2025-26"], index=0, key="mm_season")
        mm_teams = sorted(profiles[profiles["seasonYear"] == mm_season]["teamTricode"].dropna().unique().tolist())
        mm_own = m2.selectbox("Your Team", mm_teams, index=mm_teams.index("OKC") if "OKC" in mm_teams else 0, key="mm_own")
        mm_opp = m3.selectbox("Opponent", mm_teams, index=mm_teams.index("BOS") if "BOS" in mm_teams else min(1, len(mm_teams) - 1), key="mm_opp")
        min_sim = m4.slider("Min Style Similarity", 0.45, 0.90, 0.55, 0.05)
        min_h_adv = m5.slider("Min Height Edge (in)", 0.5, 5.0, 1.5, 0.5)
        mm_df = advisor.find_physical_mismatch_targets(mm_season, mm_own, mm_opp, min_style_sim=min_sim, min_height_adv=min_h_adv, max_speed_loss=0.06)
        if not mm_df.empty:
            fig_mm = px.scatter(mm_df, x="heightAdvIn", y="speedDiffMph", size="styleSimilarity", color="sameArchetype", hover_data=["ownPlayer", "oppPlayer", "wingspanAdvIn"], title=f"{mm_own} Physical Upgrades vs {mm_opp}")
            fig_mm.add_hline(y=0.0, line_dash="dash", line_color="gray")
            st.plotly_chart(fig_mm, use_container_width=True)
            st.dataframe(mm_df[["ownPlayer", "ownArchetype", "ownHeight", "ownWingspanIn", "ownSpeed", "oppPlayer", "oppHeight", "oppWingspanIn", "oppSpeed", "styleSimilarity", "heightAdvIn", "wingspanAdvIn", "speedDiffMph", "mismatchScore"]], use_container_width=True, hide_index=True)

    elif lab_view == "Hydration Sponsor & Star-Off Proof":
        gt_df = pd.DataFrame(gat_val["gatorade_tier_validation"])
        st_df = pd.DataFrame(sub_bt["star_resting_matrix"])
        g1, g2 = st.columns(2)
        with g1:
            fig_g = px.bar(gt_df, x="gatoradeTier", y="efgResidual", color="gatoradeTier", text=gt_df["efgResidual"].map(lambda v: f"{v:+.2%}"), title="eFG% Residual by Hydration Sponsor Tier (535,195 Shots)")
            fig_g.update_yaxes(tickformat="+.1%")
            st.plotly_chart(fig_g, use_container_width=True)
        with g2:
            st_df["matchupLabel"] = st_df["ownStarState"] + " vs " + st_df["oppStarState"]
            fig_st = px.bar(st_df, x="matchupLabel", y="homeNet100", color="oppStarState", text=st_df["homeNet100"].map(lambda v: f"{v:+.2f}"), title="Net Rating/100: Stars On vs Opponent Stars Resting (96,868 Stints)")
            st.plotly_chart(fig_st, use_container_width=True)
        bench_only = st.checkbox("Role Players Only", value=True, key="lab_bench_only")
        so_disp = star_off[~star_off["isStar"]] if bench_only else star_off
        st.dataframe(so_disp[["playerName", "teamTricode", "archetype", "minPerGame", "possOppStarsOff", "rawNetOppStarsOff", "rawNetOppStarsOn", "shrunkNetOppStarsOff", "starOffLift"]].head(25).round(2), use_container_width=True, hide_index=True)

    elif lab_view == "Comeback & Pace Landscape":
        cb_df = pd.DataFrame(eval_summary["comeback_rates_from_5m"])
        rp_df = pd.DataFrame(eval_summary["role_pace_summary"])
        c1, c2 = st.columns(2)
        with c1:
            fig_cb = go.Figure()
            fig_cb.add_trace(go.Bar(name="Trailing Comeback Win%", x=cb_df["deficit_bucket_at_5m"], y=cb_df["comeback_win_rate"]))
            fig_cb.add_trace(go.Bar(name="Leader Hold Win%", x=cb_df["deficit_bucket_at_5m"], y=cb_df["leader_hold_rate"]))
            fig_cb.update_layout(barmode="stack", title="Win Rates from 5:00 Q4 Mark by Deficit", yaxis_tickformat=".0%", height=350)
            st.plotly_chart(fig_cb, use_container_width=True)
        with c2:
            fig_rp = px.bar(rp_df, x="offRole", y="mean_wp_delta", color="paceTier", barmode="group", title="Empirical ΔWP by Role × Pace Tier")
            fig_rp.update_yaxes(tickformat="+.2%")
            st.plotly_chart(fig_rp, use_container_width=True)
        st.dataframe(rp_df, use_container_width=True, hide_index=True)

    elif lab_view == "2026–27 Replay & Benchmarks":
        live_meta = meta_df[meta_df["dataSource"] == "live_2026_27"].sort_values("gameDate", ascending=False)
        if not live_meta.empty:
            game_opts = {
                f"{r['gameDate']} | {r['awayTricode']} @ {r['homeTricode']} ({int(r['finalScoreAway'])}-{int(r['finalScoreHome'])}) [{r['gameId']}]": r["gameId"]
                for _, r in live_meta.iterrows()
            }
            sel_label = st.selectbox("Select 2026–27 Close Game", list(game_opts.keys()), key="rep_game_sel")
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


def main() -> None:
    eng = load_all_engines()
    _inject_sideline_css()

    with st.sidebar:
        st.header("⚙️ Model Assumptions & Weights")
        st.caption("Defaults calibrated via **96,868-stint WLS** & **535K-shot fixed effects**.")
        phil = st.selectbox(
            "Coaching Philosophy Preset",
            ["Data-Calibrated Optimal (Default)", "Fatigue & Tempo Heavy", "Length & Switch Defense", "Star-Hunting Offense"],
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
        w_fat = st.slider("Hydration Sponsor Fatigue Weight", 0.00, 2.50, float(preset_w[2]), 0.10, key="w_fat")
        w_len = st.slider("Physical Length Weight (per in)", 0.00, 0.80, float(preset_w[3]), 0.02, key="w_len")
        w_foul = st.slider("Foul-Trouble Protection Weight", 0.00, 5.00, float(preset_w[4]), 0.20, key="w_foul")
        w_gsens = st.slider("Banister Drain Sensitivity", 0.50, 1.60, float(preset_w[5]), 0.05, key="w_gsens")
        w_rim_guard = st.slider("No-Rim-Protector Guardrail Penalty", 0.00, 5.00, 2.50, 0.25, key="w_rim_guard")
        w_space_guard = st.slider("Low-Spacing Guardrail Penalty (per <3)", 0.00, 3.00, 1.25, 0.25, key="w_space_guard")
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

    h_l, h_r = st.columns([1.45, 1.0])
    with h_l:
        st.markdown("### 🏀 Gonzaga NBA Tactical & Front-Office Platform")
    with h_r:
        workspace = st.segmented_control(
            "Workspace",
            ["🏀 Coach: Sideline iPad", "🏢 GM: Front Office", "🔬 Model Lab"],
            default="🏀 Coach: Sideline iPad",
            key="top_workspace",
            label_visibility="collapsed",
        )

    if workspace == "🏢 GM: Front Office":
        _render_gm_war_room(eng)
    elif workspace == "🔬 Model Lab":
        _render_validation_lab(eng)
    else:
        _render_coach_sideline(eng, active_weights)


if __name__ == "__main__":
    main()
