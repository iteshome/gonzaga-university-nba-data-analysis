"""Unified NBA play-by-play data loader for cdnnba archives and nba_api PlayByPlayV3."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"

ARCHIVE_FILES = [
    ("2023-24_reg", "cdnnba_2023.csv", False),
    ("2023-24_po", "cdnnba_po_2023.csv", True),
    ("2024-25_reg", "cdnnba_2024.csv", False),
    ("2024-25_po", "cdnnba_po_2024.csv", True),
    ("2025-26_reg", "cdnnba_2025.csv", False),
    ("2025-26_po", "cdnnba_po_2025.csv", True),
]

CORE_COLS = [
    "gameId",
    "orderNumber",
    "actionNumber",
    "period",
    "clock",
    "timeActual",
    "actionType",
    "subType",
    "descriptor",
    "qualifiers",
    "teamId",
    "teamTricode",
    "personId",
    "playerNameI",
    "possession",
    "scoreHome",
    "scoreAway",
    "isFieldGoal",
    "shotDistance",
    "shotResult",
    "area",
    "areaDetail",
    "xLegacy",
    "yLegacy",
    "description",
]

_CLOCK_RE = re.compile(r"PT(\d+)M(\d+(?:\.\d+)?)S")


def parse_clock_seconds(clock_series: pd.Series) -> pd.Series:
    """Parse ISO-8601 NBA duration strings like 'PT04M32.10S' into float seconds."""
    extracted = clock_series.astype(str).str.extract(_CLOCK_RE)
    mins = pd.to_numeric(extracted[0], errors="coerce").fillna(0.0)
    secs = pd.to_numeric(extracted[1], errors="coerce").fillna(0.0)
    return mins * 60.0 + secs


def infer_game_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """Infer home/away team IDs, tricodes, and final scores for each gameId."""
    ordered = df.sort_values(["gameId", "orderNumber", "actionNumber"]).copy()
    ordered["dHome"] = ordered.groupby("gameId")["scoreHome"].diff().fillna(0)
    ordered["dAway"] = ordered.groupby("gameId")["scoreAway"].diff().fillna(0)

    home_rows = ordered[(ordered["dHome"] > 0) & ordered["teamId"].notna() & (ordered["teamId"] != 0)]
    away_rows = ordered[(ordered["dAway"] > 0) & ordered["teamId"].notna() & (ordered["teamId"] != 0)]

    home_map = (
        home_rows.groupby("gameId")[["teamId", "teamTricode"]]
        .agg(lambda s: s.mode().iloc[0] if len(s.mode()) else s.iloc[0])
        .rename(columns={"teamId": "homeTeamId", "teamTricode": "homeTricode"})
    )
    away_map = (
        away_rows.groupby("gameId")[["teamId", "teamTricode"]]
        .agg(lambda s: s.mode().iloc[0] if len(s.mode()) else s.iloc[0])
        .rename(columns={"teamId": "awayTeamId", "teamTricode": "awayTricode"})
    )

    finals = ordered.groupby("gameId").agg(
        finalScoreHome=("scoreHome", "max"),
        finalScoreAway=("scoreAway", "max"),
        maxPeriod=("period", "max"),
        gameDate=("gameDate", "first"),
        season=("season", "first"),
        isPlayoff=("isPlayoff", "first"),
        dataSource=("dataSource", "first"),
    )

    meta = finals.join(home_map, how="left").join(away_map, how="left").reset_index()
    meta["homeWon"] = (meta["finalScoreHome"] > meta["finalScoreAway"]).astype(int)
    meta["finalMarginHome"] = meta["finalScoreHome"] - meta["finalScoreAway"]
    return meta


def load_archive_pbp(
    files: Iterable[tuple[str, str, bool]] = ARCHIVE_FILES,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load all cdnnba archive CSVs into a standardized DataFrame plus game metadata."""
    frames = []
    for season_label, filename, is_po in files:
        path = RAW_DIR / filename
        if not path.exists():
            continue
        df = pd.read_csv(path, usecols=lambda c: c in CORE_COLS, low_memory=False)
        df["gameId"] = df["gameId"].astype(str).str.zfill(10)
        df["season"] = season_label
        df["isPlayoff"] = is_po
        df["dataSource"] = "archive_cdn"
        df["gameDate"] = df["timeActual"].astype(str).str.slice(0, 10)
        df["clockSeconds"] = parse_clock_seconds(df["clock"])
        frames.append(df)

    full = pd.concat(frames, ignore_index=True)
    full = full.sort_values(["gameId", "orderNumber", "actionNumber"]).reset_index(drop=True)
    full["scoreHome"] = (
        pd.to_numeric(full["scoreHome"], errors="coerce")
        .groupby(full["gameId"])
        .ffill()
        .fillna(0)
        .astype(int)
    )
    full["scoreAway"] = (
        pd.to_numeric(full["scoreAway"], errors="coerce")
        .groupby(full["gameId"])
        .ffill()
        .fillna(0)
        .astype(int)
    )
    full["possession"] = pd.to_numeric(full["possession"], errors="coerce").fillna(0).astype("int64")
    full["teamId"] = pd.to_numeric(full["teamId"], errors="coerce").fillna(0).astype("int64")
    full["personId"] = pd.to_numeric(full["personId"], errors="coerce").fillna(0).astype("int64")
    full["shotValue"] = np.where(
        full["actionType"] == "3pt",
        3,
        np.where(full["actionType"] == "2pt", 2, np.where(full["actionType"] == "freethrow", 1, 0)),
    )

    meta = infer_game_metadata(full)
    return full, meta


def _normalize_pbpv3_action(row_action: str, shot_val: int, desc: str) -> str:
    """Map PlayByPlayV3 actionType strings to cdnnba actionType equivalents."""
    if row_action in ("Made Shot", "Missed Shot"):
        return "3pt" if shot_val == 3 or "3PT" in desc else "2pt"
    if row_action == "Free Throw":
        return "freethrow"
    if row_action == "Rebound":
        return "rebound"
    if row_action == "Turnover":
        return "turnover"
    if row_action == "Foul":
        return "foul"
    if row_action == "Substitution":
        return "substitution"
    if row_action == "Timeout":
        return "timeout"
    if row_action == "Jump Ball":
        return "jumpball"
    if row_action == "Violation":
        return "violation"
    if row_action == "Heave":
        return "heave"
    if row_action == "" and "STEAL" in desc:
        return "steal"
    if row_action == "" and "BLOCK" in desc:
        return "block"
    return row_action.lower()


def load_live_2026_27_pbp() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and normalize the 2026-27 PlayByPlayV3 sample into the canonical PBP schema."""
    path = RAW_DIR / "pbp_2026_27_live_sample.parquet"
    if not path.exists():
        return pd.DataFrame(), pd.DataFrame()

    raw = pd.read_parquet(path)
    raw["gameId"] = raw["gameId"].astype(str).str.zfill(10)
    raw = raw.sort_values(["gameId", "period", "actionNumber", "actionId"]).reset_index(drop=True)
    raw["orderNumber"] = raw["actionNumber"].astype("int64") * 10000

    # Fill scores within each game starting from 0-0
    sh = pd.to_numeric(raw["scoreHome"], errors="coerce")
    sa = pd.to_numeric(raw["scoreAway"], errors="coerce")
    # Ensure first row of each game starts at 0 if NaN
    first_mask = ~raw["gameId"].duplicated()
    sh = sh.where(~(first_mask & sh.isna()), 0)
    sa = sa.where(~(first_mask & sa.isna()), 0)
    raw["scoreHome"] = sh.groupby(raw["gameId"]).ffill().fillna(0).astype(int)
    raw["scoreAway"] = sa.groupby(raw["gameId"]).ffill().fillna(0).astype(int)

    raw["clockSeconds"] = parse_clock_seconds(raw["clock"])
    raw["teamId"] = pd.to_numeric(raw["teamId"], errors="coerce").fillna(0).astype("int64")
    raw["personId"] = pd.to_numeric(raw["personId"], errors="coerce").fillna(0).astype("int64")
    raw["shotValue"] = pd.to_numeric(raw["shotValue"], errors="coerce").fillna(0).astype(int)

    descs = raw["description"].fillna("").astype(str)
    acts = raw["actionType"].fillna("").astype(str)
    svals = raw["shotValue"].to_numpy()
    raw["actionType"] = [_normalize_pbpv3_action(a, int(sv), d) for a, sv, d in zip(acts, svals, descs)]

    # Normalize subType and shotResult for FTs and fouls
    sub = raw["subType"].fillna("").astype(str)
    is_ft = raw["actionType"] == "freethrow"
    raw.loc[is_ft, "subType"] = sub.loc[is_ft].str.replace("Free Throw ", "", regex=False).str.strip()
    raw.loc[is_ft, "shotResult"] = np.where(descs.loc[is_ft].str.contains("MISS ", case=False), "Missed", "Made")

    # Normalize foul descriptors from PlayByPlayV3 description/subType
    is_foul = raw["actionType"] == "foul"
    raw["descriptor"] = ""
    raw.loc[is_foul & sub.str.contains("Shooting", case=False), "descriptor"] = "shooting"
    raw.loc[is_foul & sub.str.contains("Loose Ball", case=False), "descriptor"] = "loose ball"
    raw.loc[is_foul & sub.str.contains("Take", case=False), "descriptor"] = "take"
    raw.loc[is_foul & sub.str.contains("Offensive", case=False), "subType"] = "offensive"
    raw.loc[is_foul & ~sub.str.contains("Offensive|Technical", case=False), "subType"] = "personal"
    raw.loc[is_foul & sub.str.contains("Technical", case=False), "subType"] = "technical"

    # Normalize rebound subType (offensive vs defensive) using preceding shot team
    # Compute home/away teamId per game from location column
    h_map = (
        raw[(raw["location"] == "h") & (raw["teamId"] != 0)]
        .groupby("gameId")["teamId"]
        .agg(lambda s: s.mode().iloc[0])
        .to_dict()
    )
    v_map = (
        raw[(raw["location"] == "v") & (raw["teamId"] != 0)]
        .groupby("gameId")["teamId"]
        .agg(lambda s: s.mode().iloc[0])
        .to_dict()
    )

    # Infer possession teamId for PlayByPlayV3 cleanly per game
    raw["possession"] = _infer_possession_from_events(raw, h_map, v_map)
    raw["qualifiers"] = "[]"
    raw["area"] = ""
    raw["areaDetail"] = ""
    raw["season"] = "2026-27_live"
    raw["isPlayoff"] = False
    raw["dataSource"] = "live_2026_27"
    raw["timeActual"] = raw["gameDate"].astype(str)

    # Align columns
    for col in CORE_COLS:
        if col not in raw.columns:
            raw[col] = np.nan

    meta = infer_game_metadata(raw)
    return raw, meta


def _infer_possession_from_events(
    df: pd.DataFrame, home_map: dict[str, int], away_map: dict[str, int]
) -> np.ndarray:
    """Infer possessing teamId for PBP streams lacking a native possession column."""
    poss = np.zeros(len(df), dtype="int64")
    gids = df["gameId"].to_numpy()
    acts = df["actionType"].to_numpy()
    subs = df["subType"].fillna("").astype(str).to_numpy()
    descs = df["description"].fillna("").astype(str).to_numpy()
    tids = df["teamId"].to_numpy()
    locs = df["location"].fillna("").astype(str).to_numpy()
    res = df["shotResult"].fillna("").astype(str).to_numpy()

    curr_gid = None
    curr_poss = 0
    last_shot_team = 0

    for i in range(len(df)):
        gid = gids[i]
        if gid != curr_gid:
            curr_gid = gid
            curr_poss = 0
            last_shot_team = 0

        act = acts[i]
        tid = int(tids[i])
        if tid == 0 and locs[i] in ("h", "v"):
            tid = int(home_map.get(gid, 0) if locs[i] == "h" else away_map.get(gid, 0))

        h_id = int(home_map.get(gid, 0))
        a_id = int(away_map.get(gid, 0))
        other_tid = a_id if tid == h_id else (h_id if tid == a_id else 0)

        if act in ("2pt", "3pt", "heave"):
            if tid != 0:
                curr_poss = tid
                last_shot_team = tid
        elif act == "turnover":
            if tid != 0:
                curr_poss = tid
        elif act == "steal":
            if tid != 0:
                curr_poss = tid
        elif act == "freethrow":
            if tid != 0:
                curr_poss = tid
        elif act == "foul":
            if subs[i] == "offensive" and tid != 0:
                curr_poss = tid
            elif tid != 0 and other_tid != 0:
                curr_poss = other_tid
        elif act == "rebound":
            if tid != 0:
                curr_poss = tid
                # Set subType offensive/defensive if Unknown
                if subs[i] in ("Unknown", ""):
                    df.iat[i, df.columns.get_loc("subType")] = (
                        "offensive" if tid == last_shot_team else "defensive"
                    )
        elif act == "timeout" and tid != 0:
            # Keep current possession if unknown, else leave as-is
            if curr_poss == 0:
                curr_poss = tid
        elif act == "jumpball" and curr_poss == 0 and tid != 0:
            curr_poss = tid

        poss[i] = curr_poss

        # After made FG (if not followed by shooting foul / and-1 handled by next FT), possession flips
        # But the event row itself still belongs to the shooting team; next event updates curr_poss.
        _ = res[i], descs[i]

    return poss


def fetch_2026_27_sample(max_games: int = 60, max_final_margin: int = 12) -> Path:
    """Fetch recent 2026-27 close games via nba_api PlayByPlayV3 as a live current-season validation set."""
    from nba_api.stats.endpoints import leaguegamefinder, playbyplayv3

    out_path = RAW_DIR / "pbp_2026_27_live_sample.parquet"
    gf = leaguegamefinder.LeagueGameFinder(
        season_nullable="2026-27", league_id_nullable="00", timeout=20
    ).get_data_frames()[0]

    home_games = gf[gf["MATCHUP"].str.contains(r"vs\.", na=False)].copy()
    home_games["absMargin"] = home_games["PLUS_MINUS"].abs()
    close_games = home_games[home_games["absMargin"] <= max_final_margin].sort_values(
        "GAME_DATE", ascending=False
    )
    target_ids = close_games["GAME_ID"].head(max_games).tolist()

    frames = []
    for idx, gid in enumerate(target_ids):
        try:
            pbp3 = playbyplayv3.PlayByPlayV3(game_id=gid, timeout=20).get_data_frames()[0]
            if len(pbp3) == 0:
                continue
            pbp3["gameDate"] = close_games.loc[close_games["GAME_ID"] == gid, "GAME_DATE"].iloc[0]
            frames.append(pbp3)
        except Exception as exc:
            print(f"Skipping {gid}: {exc}")
        if idx < len(target_ids) - 1:
            time.sleep(0.45)

    combined = pd.concat(frames, ignore_index=True)
    combined.to_parquet(out_path, index=False)
    print(f"Saved {combined['gameId'].nunique()} live 2026-27 games ({len(combined)} rows) to {out_path}")
    return out_path


if __name__ == "__main__":
    arch, arch_meta = load_archive_pbp()
    live, live_meta = load_live_2026_27_pbp()
    print("Archive games:", len(arch_meta), "rows:", len(arch))
    print("Live 2026-27 games:", len(live_meta), "rows:", len(live))
    print("Archive null home/away:", arch_meta["homeTeamId"].isna().sum(), arch_meta["awayTeamId"].isna().sum())
    print("Live null home/away:", live_meta["homeTeamId"].isna().sum(), live_meta["awayTeamId"].isna().sum())
