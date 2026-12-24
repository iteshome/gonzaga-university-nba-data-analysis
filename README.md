# Gonzaga University — NBA Data Analysis (2027 USC Sports Data Analytics Competition)

* **GitHub Pages Portal:** https://iteshome.github.io/gonzaga-university-nba-data-analysis/
* **Streamlit Legacy Preview:** https://blank-app-g2vl479whbu.streamlit.app/ *(see Quickstart below for the primary FastAPI + React iPad Sideline & GM Workbench)*

Real-time NBA **Coach (iPad Sideline)**, **GM (Front Office War Room)**, and **Empirical Validation Lab** platform built over **3,976 NBA games (2023–26 + Dec 2026)**:

1. **🏀 Coach: Sideline iPad Workspace (`frontend/` + `api/routers/coach.py`):**
   - **Pinned WebKit-Safe Game-State Bar:** Game picker, Home/Away side, dynamic Period (`Q1–Q4`, `OT1+`), dual-precision `MM:SS` Clock (`1s` clutch precision), and `LIVE` (8s poll) vs `REPLAY` scrub mode synced directly with End-Game Co-Pilot.
   - **3-Second Action Strip + 4 Focused Sub-Views:** Next Substitution Call (active roster, `lineup_guardrails` rim/spacing checks), Hydration Sponsor Timeout Trigger, Attack Matchup Now alerts, Opponent 48-min Star-Resting Rotation Timeline, Trailing Foul vs. Defend & Foul-Up-3 optimizer, Empirical-Bayes Clutch FT Targetability, and Team Vulnerability Scouting Cards.
   - **Transparent Assumptions Drawer:** Surfaces all 9 `SubstitutionWeights` sliders and 4 coaching philosophy presets cleanly.
2. **🏢 GM: Front Office War Room (`src/gm_engine.py` + `api/routers/gm.py`):**
   - **Closing-5 Roster Stress Test:** Evaluates `C(N, 5)` top-rotation combinations for rim protection, perimeter spacing, and clutch FT safety alongside H2H playoff hunting exposure and non-star net rating deficits.
   - **Trade & FA Fit Simulator:** Quantifies before/after closing score deltas, balanced lineup repairs, stamina resilience, clutch FT%, and contender matchup verdicts.
   - **Undervalued Specialist Finder:** Identifies stamina workhorses, length-for-archetype outliers, and un-hackable closing 3&D wings.
3. **🔬 Model Lab (`api/routers/lab.py`):** Interactive ECharts proof modules for individual player fatigue curves (`535,195` shots), `3.71M` 1v1 length × speed matchups, Hydration Sponsor & Star-Off validation (`113,487` stints), comeback landscape (`84,847` clutch possessions), and local 2026–27 Win Probability replay.

## Project Structure
- `api/` — FastAPI backend wrapping `src/` with lifespan `EngineRegistry`, two-tier TTL live-feed caching, PlayByPlayV3 offline fallback, strict JSON sanitization, and built SPA serving.
- `frontend/` — React 18 + TypeScript + Vite + Tailwind CSS v4 + TanStack Query + tree-shaken Apache ECharts (`echarts/core`) iPad-first web UI.
- `src/` — Core Python analytics engines (`models.py`, `clutch_foul_engine.py`, `lineup_guardrails.py`, `substitution_engine.py`, `live_game_connector.py`, `opponent_scouting.py`, `gm_engine.py`, `fatigue_gatorade.py`, `player_fatigue_profiles.py`, `head_to_head_matchups.py`, etc.).
- `app.py` — Preserved Streamlit workbench entrypoint (`15/15` pipeline tests green).
- `tests/` & `tests_api/` — Core pipeline unit tests (`unittest`) and FastAPI contract tests (`pytest`).

## Quickstart

### 1. Run Primary iPad Sideline & GM Workbench (FastAPI + React)
On Windows:
```powershell
.\run_workbench.ps1
```
Or via Python / `uvicorn` cleanly (accessible locally at `http://127.0.0.1:8000` and on LAN iPads via `http://<your-lan-ip>:8000`):
```powershell
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

### 2. Development Mode (Vite HMR + FastAPI Proxy)
```powershell
# Terminal 1 (Backend)
uvicorn api.main:app --host 0.0.0.0 --port 8000

# Terminal 2 (Frontend with /api proxy)
cd frontend && npm install && npm run dev
```

### 3. Run Verification Suites
```powershell
python -m unittest discover -s tests -v
python -m pytest tests_api/ -v
```
