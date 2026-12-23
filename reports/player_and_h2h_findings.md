# Player-Specific Fatigue Outliers & 1v1 Head-to-Head Size/Length Findings

## 1. Player-Specific Time-Played Curves & Outliers (`src/player_fatigue_profiles.py`)
* **Scope:** **490 individual NBA players** profiled across `2023–26` non-garbage possessions (`|margin| ≤ 15`), including **213 qualified high-sample players** (`≥ 450` FGA, `≥ 80` Fresh `Hydration Sponsor ≥ 80` FGA, and `≥ 80` Fatigued `Hydration Sponsor < 60` FGA).
* **Outlier Distribution (213 Qualified Players):**
  * **Heavy-Fade Outliers (`51` players):** Steepest efficiency drop (`tiredVsFreshEFG ≤ -4.5%`) when pushed into `Hydration Sponsor < 60` — clear individual sub-out triggers:
    * **Nicolas Batum** (`LAC`, age `37`): `63.73%` Fresh eFG → `42.93%` Fatigued eFG (**`-20.80%`**; rec cap `7m`)
    * **Sam Hauser** (`BOS`, age `29`): `59.25%` → `41.57%` (**`-17.67%`**; rec cap `7m`)
    * **Kris Dunn** (`DEN`, age `32`): `54.95%` → `40.00%` (**`-14.95%`**)
    * **Immanuel Quickley** (`TOR`, age `27`): `56.47%` → `41.63%` (**`-14.83%`** across `239` tired FGA)
    * **Klay Thompson** (`MIA`, age `36`): `56.01%` → `43.19%` (**`-12.82%`**, `+8.73%` 3PA jump when tired)
    * **D'Angelo Russell** (`WAS`, age `30`): `50.94%` → `39.06%` (**`-11.88%`**, `-4.30%` rim share, `+8.35%` 3PA jump)
    * **Fred VanVleet** (`HOU`, age `32`): `54.50%` → `43.84%` (**`-10.66%`** across **`552` tired FGA**)
  * **Ironman Outliers (`52` players):** Maintain or improve efficiency under `Hydration Sponsor < 60`:
    * **Norman Powell** (`CHI`, age `33`, `534` tired FGA): `53.94%` → `61.14%` (**`+7.20%`** eFG, **`+1.95` NetRtg/100**)
    * **Peyton Watson** (`CLE`, age `24`, `200` tired FGA): `50.58%` → `59.75%` (**`+9.17%`** eFG, **`+1.44` NetRtg/100**)
    * **Kelly Oubre Jr.** (`IND`, `413` tired FGA): `47.58%` → `57.02%` (**`+9.44%`** eFG)
    * **Darius Garland** (`LAC`, `407` tired FGA): `52.26%` → `58.23%` (**`+5.97%`** eFG)
  * **Bench-Bounce Outliers (`36` players):** Players who surge most right after `6+ min` of bench rest (after `≥ 16 min` played) vs. returning with `< 2 min` rest — led by **Harrison Barnes (`+28.6%`)**, **Ziaire Williams (`+28.3%`)**, **Cole Anthony (`+22.6%`)**, **Bub Carrington (`+22.6%`)**, and **Bogdan Bogdanović (`+22.1%`)**.

---

## 2. True 1v1 Head-to-Head Size, Wingspan & Speed Matchups (`src/head_to_head_matchups.py`)
Analyzed **385,913 1v1 defender–offender season pairs** totaling **3,712,830 partial possessions** from NBA tracking matchups (`matchups_2023..2025` + playoffs), controlling for each offensive scorer's baseline efficiency (`offBaseEFG`, `offBasePts100`).

### A. Same-Type 1v1 Length × Speed Proof (`3,056,576` Partial Possessions)
| 1v1 Defender Profile vs. Same-Type Scorer | Partial Poss | FGA | Pts / 100 Poss | Pts/100 vs Off Baseline | eFG% | Fouls / 100 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Defender Taller/Longer & NOT Slower** | **575,915** | 93,667 | **19.85** | **-2.98** | 54.56% | **1.28** |
| Same Size (±1.5") | 1,009,761 | 176,888 | 21.15 | -3.09 | 53.55% | 1.45 |
| Defender Undersized / Short Wingspan | 983,343 | 200,164 | 24.00 | -0.64 | 52.42% | 1.56 |
| **Defender Taller/Longer BUT Slower** | **487,557** | 97,739 | **25.35** | **+1.40** | 55.12% | **1.92** |

**Key takeaway:** Subbing in a **taller/longer defender who is NOT slower** (`defSpeed ≥ offSpeed - 0.06 mph`) allows **`19.85` pts/100** (**`-2.98`** vs. offender baseline) and only **`1.28` shooting fouls/100**. Subbing in a taller/longer defender who **IS slower** backfires badly: **`25.35` pts/100 (`+4.38 pts/100` worse)** and **50% more shooting fouls (`1.92` vs. `1.28`)**.

### B. 1v1 Player Outliers
* **Perimeter Defenders (`≤ 6'7"`, `≥ 200` FGA) Most Exploited by Taller Scorers:**
  * **Luke Kennard** (`6'5"`, `77.25"` WS): **`+9.51%` eFG** allowed vs. taller scorers (`548` FGA)
  * **Gary Payton II** (`6'2"`): **`+7.47%` eFG** (`762` FGA)
  * **Sam Hauser** (`6'7"`, `81.25"` WS): **`+7.06%` eFG**, `+4.23` pts/100 (`430` FGA)
  * **Cam Spencer** (`6'3"`, `77.00"` WS): **`+7.03%` eFG** (`462` FGA)
  * **Zach LaVine** (`6'5"`, `80.25"` WS): **`+6.39%` eFG**, **`+19.74` pts/100** (`1,166` FGA)
* **Top 1v1 Length-Lockdown Defenders (`≥ 6'4"`, high wingspan + speed):**
  * **Rayan Rupert** (`6'7"`, `86.0"` WS, `4.71 mph`): **`-10.0%` eFG**, **`-9.59` pts/100** vs. offender baseline (`586` FGA)
  * **Cody Martin** (`6'6"`, `82.25"` WS, `4.69 mph`): **`-9.2%` eFG**, **`-8.41` pts/100** (`568` FGA)
  * **Cody Williams** (`6'7"`, `85.0"` WS, `4.76 mph`): **`-8.5%` eFG**, **`-8.38` pts/100** (`781` FGA)
  * **Bilal Coulibaly** (`6'7"`, `4.50 mph`): **`-6.7%` eFG**, **`-5.32` pts/100** (`1,710` FGA)
* **Scorers Who Punish Shorter Defenders Most (`vs Shorter - vs Taller` eFG):**
  * **Ty Jerome** (`6'5"`): `64.1%` vs. `52.0%` (**`+12.1%`**)
  * **Jordan Walsh** (`6'6"`): `54.3%` vs. `46.0%` (**`+8.2%`**, `+8.92` pts/100)
  * **Brandin Podziemski** (`6'4"`): `62.1%` vs. `55.0%` (**`+7.0%`**)
  * **Jaime Jaquez Jr.** (`6'7"`): `56.4%` vs. `50.0%` (**`+6.4%`**, `+7.42` pts/100)
