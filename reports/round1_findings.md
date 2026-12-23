# Round 1 Findings: End-Game Possession Outcomes & Pace of Play

## 1. Corpus & Methodology Summary
- **Dataset:** **3,976 NBA games** (3,916 games from 2023–26 regular season & playoffs + 60 live 2026–27 close games through Dec 21, 2026), yielding **84,847 clutch possessions** (last 5:00 of Q4 and OT).
- **Zero-Leakage Design:**
  - Team offensive rating, baseline seconds/possession, 3PA rate, and turnover rate priors are computed strictly before the 5:00 Q4 mark (minutes 0:00–43:00).
  - Cross-validation uses 5-fold `GroupKFold` grouped by `gameId`, plus strict temporal holdouts on **2025–26 Playoffs** (60 games, 1,210 possessions) and **2026–27 Live December games** (60 close games, 1,293 possessions).
  - When evaluating offensive pace choices (`Fast <8s`, `Normal 8–16s`, `Slow >16s`), defensive intentional fouls (`Intentional Foul FT`) and end-of-period buzzer expirations (`End of Period`) are separated so defensive clock-stopping isn't confused with offensive tempo decisions.

## 2. Win Probability Model Validation (Spline GAM)
| Split | Margin Filter | Possessions | Games | Log Loss | Brier | ROC-AUC | Mean Pred WP | Actual Win% |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5-Fold Group CV (`train`) | All | 82,344 | 3,856 | 0.1968 | 0.0628 | 0.9758 | — | — |
| All Games | All | 84,847 | 3,976 | 0.1951 | 0.0622 | 0.9763 | 50.21% | 50.20% |
| All Games | \|Margin\| ≤ 10 | 44,995 | 2,483 | 0.3594 | 0.1159 | 0.9183 | 52.10% | 52.10% |
| All Games | \|Margin\| ≤ 5 | 27,063 | 1,793 | 0.5011 | 0.1675 | 0.8304 | 53.75% | 53.71% |
| Holdout: 2025–26 Playoffs | \|Margin\| ≤ 10 | 562 | 36 | 0.3387 | 0.1027 | 0.9305 | 52.97% | 53.02% |
| Holdout: 2026–27 Live | \|Margin\| ≤ 10 | 971 | 54 | 0.3441 | 0.1078 | 0.9284 | 52.82% | 51.91% |

## 3. Comeback Win Rates from the 5:00 Q4 Mark
| Deficit at ~5:00 Q4 | Games | Comeback Win% | Leader Hold% |
| :--- | ---: | ---: | ---: |
| 1–3 pts | 610 | 35.90% | 64.10% |
| 4–6 pts | 577 | 24.26% | 75.74% |
| 7–9 pts | 511 | 9.78% | 90.22% |
| 10–12 pts | 441 | 2.49% | 97.51% |
| 13–16 pts | 532 | 1.13% | 98.87% |

## 4. Key Pace & Possession Outcome Findings (`|Margin| ≤ 8`, `Clock ≤ 4:00`, excl. Int. Fouls)
1. **Keeping a Lead (`Leading`):**
   - **Slow (>16s)** possessions (avg `22.04s`) are the *only* positive expected-WP pace tier (`+0.30%` ΔWP per possession; `+0.30%` above model-expected win rate), driven by dramatically lower turnovers (**13.4% total TOV / 6.5% live-ball TOV**).
   - **Fast (<8s)** possessions while leading suffer a **29.9% turnover rate (18.0% live-ball TOV)** and lose `-0.23%` ΔWP (`-0.65%` vs expected win rate).
   - *Nuance:* With **2:30 left up +5**, balanced/rim-attacking half-court offense (`12.7s`, `1.296 PPP`) still beats pure stall ball (`+0.68%` vs `+0.18%` ΔWP). Inside **0:35 left up +3**, **Slow Clock-Drain + Rim/Ball-Security (`21.3s`)** dominates (`+2.57%` ΔWP).
2. **Mounting a Comeback (`Trailing`):**
   - **Fast (<8s)** possessions (`4.66s` avg) generate **`+0.74%` ΔWP per possession** (`1.212 PPP` while burning minimal clock: `-5.61%` clock cost vs `-9.26%` for slow possessions).
   - **Slow (>16s)** possessions (`21.31s` avg) when trailing destroy comeback odds (**`-0.94%` ΔWP**, **`-1.61%` below expected win rate**).
   - *Convexity in tight clock windows:* Down **-4 with 0:45 left**, **`Fast (<8s) + 3PT Hunt`** (`1.076 PPP`, `+1.15%` ΔWP) slightly edges **`Fast (<8s) + Rim/FT Pressure`** (`1.428 PPP`, `+1.11%` ΔWP) because turning a 2-possession deficit into a 1-point game outweighs pure average PPP.
3. **Tied Games:**
   - **Normal (8–16s)** half-court offense (`12.78s`) achieves the lowest turnover rate (**12.0%**) and outperforms expected win rate by **`+1.29%`**.

## 5. Round 2 Roadmap (Next Layers)
1. **Intentional Foul Optimization:** Compare `Defend Straight Up` vs `Intentional Foul` thresholds (trailing by 3–8 under 1:15, plus the "Foul Up 3" decision boundary under 0:12).
2. **Shrinkage-Adjusted Clutch Free Throw Targets:** Hierarchical empirical-Bayes FT% blending season/career baseline with high-leverage/fatigue adjustments (avoiding small-sample clutch traps).
3. **Comeback Tactical Levers vs. Shooting Variance:** Separate opponent turnover vulnerability vs. press/trap schemes from 3P% luck, and plug in player/lineup stints once the Jan 25 USC dataset schema is released.
