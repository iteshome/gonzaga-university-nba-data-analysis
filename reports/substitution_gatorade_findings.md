# Full-Game Substitution Opportunities, Hydration Sponsor Readiness & Physical Matchup Findings

## 1. Full-Game Stint & Player Biometric Corpus
- **5v5 Stints Reconstructed (`src/stint_engine.py`):** **113,487 verified 5v5 stints** (**1,134,870 player-stints**) across **3,916 NBA games** (2023–26 regular season & playoffs), with **98.5%** exact 5-starter period inference (`31,260 / 31,734` team-periods).
- **Fatigue Event Sample (`src/fatigue_gatorade.py`):** **535,195 non-garbage-time (`|margin| ≤ 15`) field goal attempts** from players with ≥100 season attempts.
- **Player Biometrics, Combine & Speed (`src/player_profiles.py`):** **2,224 player-season profiles** across 2023–24, 2024–25, 2025–26, and **2026–27** (`501` active current-season players), combining `LeagueDashPlayerBioStats` height/weight, `DraftCombineStats` wingspans (**62.9% coverage**), `LeagueDashPtStats` (`SpeedDistance`) on-court tracking speed (`avgSpeed`, `avgSpeedOff`, `avgSpeedDef`), and 6 style-based archetypes.

---

## 2. Empirical Hydration Sponsor Readiness Model (`0–100`)
Derived from within-player shooting residuals (`eFG - player_season_eFG`) controlling for player identity and non-garbage margin:
* **Continuous Stint Curve:** Players warm up (`0–2m`: `-0.68%` eFG), hit peak rhythm at **`4–6 min` (`+0.82%` eFG)**, then drop sharply at **`10–12 min` (`-1.99%` eFG)** and **`12+ min` (`-1.96%` eFG, 3PA share jumps from `40.7%` to `47.6%`)**.
* **Cumulative Game Load:** Efficiency holds steady through `18–24m` (`+0.41%` eFG) before dropping **`-0.76%` at `24–30m`**, **`-1.69%` at `30–36m`**, and **`-3.19%` at `36+ min`**.
* **Bench Recovery:** Among players with `≥ 18` cumulative minutes returning to the court, **6–10 minutes of bench rest** restores eFG% to **`+1.05%`** above baseline (vs. **`-1.31%`** with no bench rest — a **`+2.36%` eFG recovery**).
* **Validation Across 535,195 Shots by Hydration Sponsor Tier:**
  | Hydration Sponsor Tier | Shots | Avg Cont Min | Avg Cum Min | Avg Rest Min | Mean eFG% | Within-Player eFG Residual | 3PA Share | Rim Share |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | Peak / Fresh (80–100) | 290,838 | 2.32 | 9.17 | 2.78 | 54.49% | **+0.17%** | 41.20% | 31.88% |
  | Normal (60–79) | 164,203 | 5.22 | 16.02 | 0.42 | 54.42% | **+0.21%** | 40.01% | 32.40% |
  | Fatigued (40–59) | 55,046 | 7.33 | 24.01 | 0.06 | 53.69% | **-0.44%** | 39.28% | 31.51% |
  | Redline (<40) | 25,108 | 10.30 | 31.89 | 0.08 | 51.37% | **-2.46%** | 42.46% | 29.85% |

---

## 3. Backtested Opponent Vulnerability & Physical Matchup Opportunities
### A. Opponent "Stars Resting" Windows (`96,868` non-garbage stints, `737,915` poss)
| Own Lineup | Opponent Lineup | Stints | Possessions | Home Net Rating / 100 | eFG% Diff |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Own Star(s) On | Opp Star(s) On | 57,935 | 463,506 | +1.11 | +0.92% |
| **Own Star(s) On** | **Opp Stars Resting (0 Stars)** | **15,702** | **110,189** | **+4.72** | **+4.10%** |
| Own Stars Off | Opp Star(s) On | 15,380 | 107,510 | -3.27 | -2.82% |
| Own Stars Off | Opp Stars Resting (0 Stars) | 7,851 | 56,710 | +0.89 | +0.82% |

Subbing or keeping a star on court when the opponent rests all stars generates **`+3.61` Net Rating/100** over normal star-vs-star minutes and **`+3.83` Net Rating/100** over bench-vs-bench minutes.

### B. Physical Length Without Speed Loss (`|Height Δ| ≥ 1.5"` & `Speed Δ ≥ -0.04 mph`)
| Physical Matchup (Home vs Away) | Stints | Possessions | Talent-Adjusted Residual NetRtg/100 |
| :--- | ---: | ---: | ---: |
| **Taller (+1.5"+) & Not Slower** | **5,562** | **40,508** | **+0.80** (**+1.85** vs Balanced, **+2.06** vs Shorter) |
| Balanced / Mixed | 85,343 | 653,983 | -1.05 |
| Shorter (-1.5"-) & Not Faster | 5,963 | 43,424 | -1.26 |

### C. 2026–27 "Same-Type, Taller / Longer Wingspan, Not Slower" Examples (`OKC vs BOS`)
* **Nikola Topić (`6'6"`, `4.63 mph`) vs. Payton Pritchard (`6'1"`, `4.33 mph`):** Style similarity `0.660`, **`+5.0"` height**, **`+0.30 mph` faster**.
* **Cason Wallace (`6'3"`, `80.50"` wingspan, `4.55 mph`) vs. Mike Conley (`6'0"`, `77.75"` wingspan, `4.60 mph`):** Style similarity `0.792`, **`+3.0"` height**, **`+2.75"` wingspan**, same speed (`-0.05 mph`).
* **Aday Mara (`7'3"`, `90.0"` wingspan, `4.14 mph`) vs. Mitchell Robinson (`7'0"`, `4.05 mph`):** Style similarity `0.702`, **`+3.0"` height**, **`+0.09 mph` faster**.
