"""Lifespan EngineRegistry loader and FastAPI dependency injection."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import Request

from api.cache import LiveFeedCache
from src.clutch_foul_engine import load_clutch_ft_table
from src.models import MODELS_DIR, PROCESSED_DIR, EndGameRecommender
from src.opponent_scouting import load_scouting_tables
from src.substitution_engine import SubstitutionAdvisor

REPORTS_DIR = PROCESSED_DIR.parent.parent / "reports"
RAW_V3_PBP_PATH = PROCESSED_DIR.parent / "raw" / "pbp_2026_27_live_sample.parquet"


@dataclass
class EngineRegistry:
    """In-memory analytics registry loaded once during FastAPI lifespan."""

    rec: EndGameRecommender
    meta_df: pd.DataFrame
    advisor: SubstitutionAdvisor
    profiles_df: pd.DataFrame
    resilience_df: pd.DataFrame
    star_off_df: pd.DataFrame
    p_fat_sum: pd.DataFrame
    p_fat_curves: pd.DataFrame
    h2h_pairs: pd.DataFrame
    h2h_def_cards: pd.DataFrame
    h2h_off_cards: pd.DataFrame
    clutch_ft_df: pd.DataFrame
    vuln_df: pd.DataFrame
    rot_df: pd.DataFrame
    eval_summary: dict[str, Any]
    gat_val: dict[str, Any]
    sub_bt: dict[str, Any]
    h2h_findings: dict[str, Any]
    live_2026_27_meta: pd.DataFrame
    h2h_def_names: list[str]
    h2h_off_names: list[str]
    profiles_latest_by_id: dict[int, dict[str, Any]]
    raw_v3_pbp_df: pd.DataFrame | None = None
    live_cache: LiveFeedCache = field(default_factory=LiveFeedCache)


def build_engine_registry() -> EngineRegistry:
    """Load all processed parquet tables, joblib models, and validation reports."""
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

    live_2026_27_meta = (
        meta_df[meta_df["dataSource"] == "live_2026_27"]
        .sort_values("gameDate", ascending=False)
        .reset_index(drop=True)
    )
    h2h_def_names = sorted(h2h_pairs["def_playerName"].dropna().astype(str).unique().tolist())
    h2h_off_names = sorted(h2h_pairs["off_playerName"].dropna().astype(str).unique().tolist())

    latest_prof = profiles_df.sort_values("seasonYear").drop_duplicates("playerId", keep="last")
    profiles_latest_by_id = {int(r["playerId"]): r.to_dict() for _, r in latest_prof.iterrows()}

    raw_v3_pbp_df = pd.read_parquet(RAW_V3_PBP_PATH) if RAW_V3_PBP_PATH.exists() else None

    return EngineRegistry(
        rec=rec,
        meta_df=meta_df,
        advisor=advisor,
        profiles_df=profiles_df,
        resilience_df=resilience_df,
        star_off_df=star_off_df,
        p_fat_sum=p_fat_sum,
        p_fat_curves=p_fat_curves,
        h2h_pairs=h2h_pairs,
        h2h_def_cards=h2h_def_cards,
        h2h_off_cards=h2h_off_cards,
        clutch_ft_df=clutch_ft_df,
        vuln_df=vuln_df,
        rot_df=rot_df,
        eval_summary=eval_summary,
        gat_val=gat_val,
        sub_bt=sub_bt,
        h2h_findings=h2h_findings,
        live_2026_27_meta=live_2026_27_meta,
        h2h_def_names=h2h_def_names,
        h2h_off_names=h2h_off_names,
        profiles_latest_by_id=profiles_latest_by_id,
        raw_v3_pbp_df=raw_v3_pbp_df,
    )


def get_engines(request: Request) -> EngineRegistry:
    """FastAPI dependency returning the cached EngineRegistry from app.state."""
    return request.app.state.engines
