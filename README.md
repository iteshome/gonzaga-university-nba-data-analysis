# Gonzaga University — NBA Data Analysis (2027 USC Sports Data Analytics Competition)

* **Live Interactive App:** https://blank-app-g2vl479whbu.streamlit.app/
* **GitHub Pages Portal:** https://iteshome.github.io/gonzaga-university-nba-data-analysis/

Real-time NBA coaching, substitution, and end-game decision workbench built over **3,976 NBA games (2023–26 + Dec 2026)**:

1. **Live Game Center (`🔴 Live Game Center`):** Connects to `nba_api.live` (`ScoreBoard`, `BoxScore`, `PlayByPlay`) for active-roster filtering, exact 5v5 `oncourt` lineups, foul-trouble protection, real-time Hydration Sponsor readiness scores, and automatic Q4 last-5:00 strategy calls.
2. **Full-Game Substitution, Hydration Sponsor & 1v1 Matchup Engine (Q1–Q4):**
   - **113,487 verified 5v5 stints** (`98.5%` exact 5-starter period inference) and **535,195 non-garbage fatigue shots**.
   - **Hydration Sponsor Readiness Score (`0–100`):** Calibrated to a **Two-Compartment Banister Exponential Model** (`tau_acute = 17.45m`, `tau_recovery = 9.35m`), plus individual curves & shrunk z-scored outliers across **490 NBA players**.
   - **Opponent Star-Resting Window Detector** (`+4.72` Net Rating/100 when own star faces 0 opponent stars) & **1v1 Head-to-Head Length × Speed Scout** across **3.71M partial possessions** (`19.85` pts/100 when taller/longer & not slower vs. `25.35` when slower).
3. **End-Game Strategy Co-Pilot (Last 5:00 of Q4 & OT):** Quantile-Spline GAM Win Probability, time-adaptive historical similarity matching, and ex-ante Pace × Shot-Profile strategy evaluation across **84,847 clutch possessions**.

## Project Structure
- `src/data_loader.py` — Unified PBP loader (`cdnnba` archives + `nba_api` `PlayByPlayV3`).
- `src/possession_engine.py` — Last-5:00 possession reconstruction, pace tiers, and outcome taxonomy.
- `src/models.py` — Spline GAM Win Probability, similarity matcher, and pace strategy simulator.
- `src/evaluate.py` — End-game calibration, comeback curves, and Role × Pace backtests.
- `src/player_profiles.py` — 4-season (`2023–27`) biometrics, combine wingspans, tracking speed, and style archetypes.
- `src/stint_engine.py` — Full-game 5v5 stint reconstruction and player fatigue/bench-rest timelines.
- `src/fatigue_gatorade.py` — Banister Hydration Sponsor stamina model and per-player stamina resilience.
- `src/player_fatigue_profiles.py` — Individual player fatigue curves, Empirical-Bayes shrinkage, and z-scored outliers.
- `src/head_to_head_matchups.py` — 1v1 tracking matchup analysis (`3.71M` partial possessions) for size, wingspan, and speed.
- `src/substitution_engine.py` — `SubstitutionAdvisor` with WLS-calibrated, user-adjustable `SubstitutionWeights`.
- `src/live_game_connector.py` — Live `nba_api.live` slate, active-roster, foul, and PBP replay connector.
- `src/model_benchmarks.py` — Out-of-sample GroupKFold CV & holdout benchmarks across candidate models.
- `app.py` — Unified 9-tab Streamlit + Plotly coaching workbench.
- `docs/index.html` — GitHub Pages competition portal.
- `tests/test_pipeline.py` — Unit and integration test suite (`11` tests).

## Quickstart
```powershell
# Run all tests
uv run python -m unittest discover -s tests -v

# Launch interactive 9-tab dashboard
uv run streamlit run app.py
```
