# Data Leakage Technical Audit & Vulnerability Report — Sea-Tac Tomorrow

**Project:** Sea-Tac Tomorrow — Forecasting Next-Day Flight Disruptions (BUS AN 517 · Team 20)  
**Audit Date:** November 28, 2026  
**Codebase & Live Verification:** `src/data.py`, `src/train.py`, `src/leakage_audit.py`, `tests/test_leakage.py` (`5/5` automated tests passing)  
**Held-Out Evaluation Scope:** `243` unseen 2026 days (`2026-01-01` → `2026-08-31`), evaluated **once** on frozen models selected strictly on `2025` validation.

---

## 1. Executive Summary & Current Vulnerability Status

> **Bottom Line for Teammates & Demo Day Judges:**  
> *Sea-Tac Tomorrow* has **zero structural data leakage** (0 Red vulnerabilities). All 4 classic ML leakage vectors—post-hoc target columns, rolling-window contamination, temporal split peeking, and preprocessing/scaler leakage—are **eliminated and proven by automated unit tests**. The remaining 2 subtle operational proxy gaps (**observed vs. 24-hr forecast weather** and **full-day vs. 6:00 PM `lag_1` counts**) are **openly disclosed and sensitivity-tested on the frozen 2026 test set without refitting**, and will be measured in a **30-day shadow-mode pilot**. Because these inputs are not fully available at 6 PM, live 6 PM accuracy will likely be lower than this backtest. Under simulated error of assumed size on *both* proxies at once, the frozen 2026 models still beat the 4-week rolling baseline by **−31% MAE (`22.74` vs. `32.82`)**, maintain **`3.2×` base-rate PR-AUC (`0.586` vs. `0.185`)**, and deliver **`60.7%` High-Alert recall (`2.3×` baseline `26.7%`)**.

### Current Leakage Vulnerability Scorecard (As of November 28, 2026)

| # | Leakage Vector | Status | Proof / Empirical Impact on Held-Out 2026 | Remediation / Closure Path |
|---|---|---|---|---|
| **1** | **Target / Post-Hoc Column Leakage** | **GREEN** *(Eliminated)* | `0` post-departure columns (`DepDelayMinutes`, `Cancelled`, `DepDel15`, etc.) in 28 `FEATURE_COLS`. Automated test passes (`test_no_posthoc_target_columns_in_features`). | Closed permanently in `src/data.py` & CI test suite. |
| **2** | **Rolling-Window & Lag Leakage** | **GREEN** *(Eliminated)* | Every lag/rolling feature built off `.shift(1)`. Direct perturbation test injects `+999` disruptions on day `t` & `t+1` → **`0.0` bit-for-bit delta** on day `t` lags (`test_perturbation_zero_future_flight_leakage`). | Closed permanently in `src/data.py` & perturbation test. |
| **3** | **Temporal Split & Peeking Leakage** | **GREEN** *(Eliminated)* | Strict chronological split: Train `2023–2024` (`703d`) < Val `2025` (`365d`) < Held-Out Test `2026` (`243d`). Model selection & `0.72` cost cutoff locked on `2025` val; `2026` evaluated once. | Closed permanently in `src/train.py` (`test_strict_chronological_temporal_splits`). |
| **4** | **Preprocessing & Scaling Leakage** | **GREEN** *(Eliminated)* | `StandardScaler()` is wrapped inside scikit-learn `Pipeline` for both `RidgeCV` and `LogisticRegression` and fit exclusively on `X_train` (`2023–2024`). | Closed permanently via `Pipeline` encapsulation in `src/train.py`. |
| **5** | **Observed vs. 24-Hr Forecast Weather Proxy** | **YELLOW** *(Disclosed & Sensitivity-Tested)* | 100-run Monte Carlo 24-hr forecast-noise stress test shifts MAE by only **`+0.11` flights** (`21.02 → 21.13 ± 0.17`, PR-AUC `0.674 → 0.657`). Zero-weather ablation still hits **`MAE 21.61` (−34% vs. baseline)**; **`84.5%`** of `|SHAP|` is non-weather. | **30-Day Shadow Pilot:** Log live 6:00 PM NWS / Open-Meteo 24-hr forecasts daily and retrain before full rollout. |
| **6** | **6:00 PM Intraday `lag_1` Cutoff Proxy** | **YELLOW** *(Disclosed & Sensitivity-Tested)* | BTS CSV (`sea_departures.csv`) is date-stamped only (no departure hour), so `lag_1` reflects full-day `t−1` vs. ~75–80% completed by 6:00 PM. Conservative `±20%` full-day `lag_1` noise shifts MAE by **`+1.69` flights** (`21.02 → 22.71 ± 0.59`, PR-AUC `0.588`); `lag_1` carries **`22.2%`** of `|SHAP|`. Combined weather + `lag_1` noise: **`MAE 22.74` (−31% vs. baseline)**. | **#1 Shadow-Pilot Priority:** Log true `disrupted_as_of_1800` snapshots alongside 6:00 PM forecasts during the 30-day pilot and retrain. |

---

## 2. Chronological History: How the Leakage Problem Surfaced and Evolved

This audit traces directly from an observation raised during team review through five distinct technical phases:

1. **Origin — The Teammate's Flag (Nov 28, 1:02 PM PST):**  
   While reviewing the 6:00 PM evening-before operational design, a teammate raised a sharp methodological concern:
   > *"One thing to watch: at 6 PM we only have tomorrow's weather forecast, not the actual weather, so we need to be careful about leakage."*

2. **Phase 1 — Empirical Investigation of Historical Forecast APIs (Investigated & Rejected Swapping):**  
   Before assuming we could simply swap the weather source, we empirically probed Open-Meteo's historical forecast endpoints for SEA (`47.4502, -122.3088`):
   - `previous-runs-api.open-meteo.com` (`previous_day1`, true 24-hour lead forecasts) returned `[None, None, None]` for Jan 2024—the free archive does not cover our `2023–2024` training window.
   - `historical-forecast-api.open-meteo.com` returns 0-hour stitched day-of model runs rather than true 6:00 PM evening-before forecasts.
   - **Decision:** Rather than introducing a broken or misleading API swap—or peeking at 2026 by refitting—we kept the clean `2023–2026` Open-Meteo Archive baseline frozen and designed **zero-refit perturbation and ablation stress tests** directly on held-out 2026.

3. **Phase 2 — Full Pipeline Audit & Live What-If Simulator (PR #1, Merged `2ec27dc`):**  
   We added the interactive `Live Tomorrow & What-If Simulator` (`src/live.py`) using live Open-Meteo tomorrow forecasts, verified exact linear SHAP parity (`0.0` max abs diff vs. saved 2026 SHAP), and surfaced the initial weather-leakage sensitivity table inside the Streamlit app's audit expander and `MODEL_CARD.md`.

4. **Phase 3 — Reproducible Anti-Leakage Engine & Automated Unit Tests (PR #2, Open):**  
   To move from narrative reassurance to reproducible software verification, we built `src/leakage_audit.py` and `tests/test_leakage.py`, proving bit-for-bit `.shift(1)` lag isolation under `+999` future mutation, zero forbidden post-hoc columns, strict chronological splits, and 100-run Monte Carlo 24-hr forecast-noise robustness, wired directly into the app's green audit status banner (`artifacts/leakage_audit.{csv,json}`).

5. **Phase 4 — Discovering & Sensitivity-Testing the 6:00 PM Intraday `lag_1` Cutoff (Graduate Deep-Dive Upgrade):**  
   A deeper graduate-level audit of `sea_departures.csv` (`FlightDate, Reporting_Airline, Origin, Dest, DepDelayMinutes, DepDel15, Cancelled` — no `CRSDepTime` column) surfaced a **second, subtler evening-cutoff proxy**: `lag_1_disrupted` reflects full-day `t − 1` counts through 11:59 PM rather than the ~75–80% of departures completed by 6:00 PM.  
   Running a zero-refit 100-run Monte Carlo stress test on `lag_1` (propagated consistently into `lag_1_rate`, `roll_7d_mean`, and `roll_28d_mean`) plus a combined weather + `lag_1` stress test produced a **counterintuitive, high-value finding**:
   - **Weather forecast error** adds only **`+0.11` MAE** (`15.5%` of `|SHAP|`).
   - **6:00 PM `lag_1` cutoff uncertainty** adds **`+1.69` MAE** (`22.2%` of `|SHAP|`) — roughly **15× larger** than weather forecast error, yet still leaves the model **−31% better than the 4-week baseline (`22.74` vs. `32.82`)** even when both noise sources hit simultaneously.

---

## 3. Technical Proof & Quantitative Stress-Test Results

All stress tests below evaluate the **exact frozen 2026 models** (`artifacts/reg_model.joblib` Ridge regressor and `artifacts/clf_model.joblib` class-weighted Logistic Regression at the 2025-tuned `0.72` threshold) across all `243` unseen 2026 days (`2026-01-01` → `2026-08-31`) with **zero refitting and zero peeking**.

### 3.1 Structural Invariants Verified in Code (`tests/test_leakage.py`)

- **Post-Hoc Column Exclusion (`src/data.py:241-330`):** Asserts zero intersection between `FEATURE_COLS` (28 features) and `{disrupted, cancelled, disruption_rate, is_high, actual_tier, DepDel15, DepDelayMinutes, Cancelled}`.
- **Bit-for-Bit Perturbation Proof (`src/leakage_audit.py:94-116`):** Mutates `disrupted += 999` and `disruption_rate = 0.99` on day `T` and day `T+1` at probe rows `(60, 400, 1100)`, recomputes all 9 lag/rolling columns (`lag_1_disrupted`, `lag_2_disrupted`, `lag_7_disrupted`, `lag_1_rate`, `roll_7d_mean`, `roll_7d_max`, `roll_7d_std`, `roll_28d_mean`, `same_dow_4wk_mean`), and asserts `max_abs_delta == 0.0`.
- **Chronological Split Integrity (`src/train.py:145-191`):** Asserts `max(Train Date) < min(Val Date)` and `max(Val Date) < min(Test Date)` with disjoint date sets:
  - Train: `2023-01-29 → 2024-12-31` (`703` days, `7.8%` High rate)
  - Validation: `2025-01-01 → 2025-12-31` (`365` days, `15.3%` High rate)
  - Held-Out Test: `2026-01-01 → 2026-08-31` (`243` days, `18.5%` High rate)
- **In-Pipeline Scaling (`src/train.py:194-260`):** `StandardScaler()` runs strictly inside `Pipeline([("scaler", StandardScaler()), ("model", ...)])` fit on `X_train` only—never across `Val` or `Test`.

### 3.2 Held-Out 2026 Operational Proxy Stress Tests (`artifacts/leakage_audit.csv`, Seed `42`)

| 2026 Held-Out Test Scenario (243 Unseen Days) | Ridge MAE *(vs. `32.82` 4-Wk Base)* | Δ MAE vs. Benchmark | High-Alert PR-AUC *(vs. `0.185` Base)* | High-Alert Recall *(vs. `26.7%` Base)* | Operational Takeaway |
|---|---:|---:|---:|---:|---|
| **Observed Archive Benchmark** *(Full 28 features)* | **21.02** *(−36%)* | `0.00` | **0.674** *(3.6×)* | **62.2%** *(2.3×)* | Reported held-out benchmark |
| **24-Hr Weather Forecast Noise** *(100 runs: ±3°F, ±35% rain, ±40% snow, ±25% wind)* | **21.13** *(±0.17)* | `+0.11` | **0.657** *(3.6×)* | **62.6%** *(2.3×)* | Negligible impact; weather is only `15.5%` of `|SHAP|` |
| **Zero-Weather Ablation** *(All 8 weather vars set to train medians)* | **21.61** *(−34%)* | `+0.59` | **0.669** *(3.6×)* | **62.2%** *(2.3×)* | **`84.5%`** of `|SHAP|` is published schedule + `.shift(1)` lags + calendar |
| **6:00 PM `lag_1` Cutoff Noise** *(100 runs: ±20% day `t−1` tail noise propagated to `lag_1_rate`, `roll_7d`, `roll_28d`)* | **22.71** *(±0.59)* | `+1.69` | **0.588** *(3.2×)* | **59.8%** *(2.2×)* | Larger proxy sensitivity than weather (`lag_1` = `22.2%` of `|SHAP|`) |
| **Combined 6:00 PM Proxy Stress Test** *(Weather Forecast + `lag_1` Cutoff Noise simultaneously)* | **22.74** *(±0.57, −31%)* | `+1.72` | **0.586** *(3.2×)* | **60.7%** *(2.3×)* | **Simulated 6:00 PM scenario (assumed error sizes)** — still well ahead of baseline |
| **Full `lag_1` Ablation** *(Replace day `t−1` with `t−2` — full 24-hr reporting delay)* | **26.76** *(−18%)* | `+5.74` | **0.469** *(2.5×)* | **46.7%** *(1.7×)* | Even completely blinded to yesterday, still beats baseline decisively |

*Note on conservatism:* Because ~75–80% of SEA departures occur before 6:00 PM, perturbing the *entire* `lag_1` daily total by `±20%` corresponds to an extreme `±80%` estimation error on the unobserved 6:00 PM–midnight evening quarter (e.g., an unpredicted late-evening storm surge). This makes the scenario conservative for random error, but it does not cover systematic error (for example, a storm that hits after 6 PM), so it is not a bound on live accuracy.

---

## 4. How Addressing Leakage Improves Model Bias & Model Shortcomings

Preventing data leakage is not merely an evaluation formality—it directly corrects five modeling pathologies that degrade real-world performance:

1. **Eliminates Evaluation Optimism Bias (Preventing Day-1 Deployment Shock):**  
   Random k-fold splits or unshifted rolling features allow tomorrow's storm or holiday congestion regime to leak into training folds, creating artificially low offline errors that collapse immediately on live Day 1. Strict year-by-year splitting (`2023–2024 → 2025 → 2026`) removed optimism bias and exposed the real **2026 operational regime shift**: median daily disruptions jumped **`+15%`** (`83.5 → 96.0`) and High-Alert frequency rose from **`7.8%` → `15.3%` → `18.5%`** even while input feature PSI stayed low (`0.045–0.090`).

2. **Prevents Shortcut Learning, Coefficient Bias & Corrupted SHAP Explanations:**  
   When a leaky proxy (e.g., unshifted `roll_7d_mean` or same-day `DepDelayMinutes`) enters the feature matrix, linear models (`Ridge`, `LogisticRegression`) and tree ensembles (`RandomForest`, `XGBoost`) assign disproportionate weight to the shortcut and shrink true structural coefficients (scheduled flight volume, carrier mix, calendar surges, weather) toward zero. That causes severe **parameter estimation bias** and ruins Week 4 **SHAP explanations**—feeding station managers spurious drivers instead of actionable operational causes. Removing structural leakage and auditing global `|SHAP|` confirmed healthy attribution (`84.5%` schedule/lag/calendar, `15.5%` weather).

3. **Prevents Wrong Model Selection via Honest Bias–Variance & Extrapolation Diagnostics:**  
   Under leaky random splits, flexible tree ensembles (`RandomForest`, `XGBoost`) memorize local seasonal pockets and appear artificially dominant. Under clean chronological out-of-time evaluation, the upward 2026 volume trend exposed **tree-leaf extrapolation bias** (decision trees cap predictions at training maxima). As a result, regularized **Ridge (`MAE 21.02`, `R² 0.62`)** cleanly outperformed `RandomForest` (`MAE 21.25`, `R² 0.59`) and `XGBoost` (`MAE 21.51`, `R² 0.57`), and **Logistic Regression (`PR-AUC 0.674`)** beat `XGBoost` (`PR-AUC 0.638`) while respecting the `≤20%` standby capacity cap.

4. **Eliminates Classification Threshold & Asymmetric Dollar-Cost Miscalibration:**  
   Under Week 3's asymmetric cost matrix (`FN = $12,000` understaffed High day vs. `FP/TP = $2,500` standby call-in, `≤20%` crew capacity cap on 2025 val), leaked validation probabilities are systematically **overconfident** (clustered near `0` and `1`). Tuning a dollar-optimal cutoff on leaked probabilities yields a threshold that misfires in production. Tuning strictly on clean `2025` validation produced a calibrated **`0.72`** cutoff that transferred cleanly onto unseen `2026` (`21.0%` flag rate vs. `28.8%` for the 2025-tuned `127` rule, `62.2%` recall, **`~$125k/yr` net annualized savings** paying `$2,500` on all standby calls).

5. **Surfaces Genuine Model Failure Modes So Week 6 Guardrails Can Catch Them:**  
   Leakage masks structural blind spots. Clean 2026 evaluation forced honest error analysis (`artifacts/worst_15_misses_2026.csv`) that surfaced three concrete limitations and directly shaped our production guardrails:
   - **Extreme Tail Snow (`2026-03-13`):** `6.31 in` snow (`5.4×` the 2023–2025 99th pct of `1.17 in`) caused `371/429` disruptions (`172` cancellations). Ridge called `HIGH` (`150.8`) and fired the snow guardrail, while Logistic Regression suffered rare-snow collinearity (`P = 0.00`)—proving why both regression tier and 99th-percentile guardrails must co-trigger escalation.
   - **Linearity Bias on Extreme Wind (`2026-03-11`):** `57.3 mph` gusts + `1.06 in` rain caused `156` disruptions; linear Ridge underpredicted (`74.4`), **but** our automated 99th-percentile Out-of-Range Guardrail caught it automatically.
   - **Unobservable Mid-Day Shocks (`2026-07-16` & `2026-08-24`):** `331` and `234` disrupted flights in mild weather (carrier IT outages / FAA NAS ground stops invisible at 6:00 PM) → proves why Week 6 **Human-in-the-Loop ("Confirm First")** + 5:00 AM morning FAA NAS check is essential.

---

## 5. Alignment With BUS AN 517 Weeks 1–6 & Demo Day Rubric

| Course Module / Rubric Category | Exact Graded Requirement (`COURSE_RUBRIC.md`) | How Our Anti-Leakage Work Earns Full Marks |
|---|---|---|
| **W1: Evaluation & Lifecycle** *(Technical Execution, 10 pts)* | Pre-Training Audit → Offline Val → Held-Out Test (no peeking) → Drift (PSI); *"Compared to what?"* | Strict `2023–2024 / 2025 / 2026` split; every stress-test row benchmarked directly against the `32.82` 4-week rolling baseline; contrasts calm input PSI (`0.045–0.090`) with `+15%` target drift. |
| **W2: Regression & Bias–Variance** *(Technical Execution, 10 pts)* | `Pipeline(StandardScaler, Ridge)` fit on train only; residual outlier audit. | Zero scaler leakage; honest temporal evaluation proves why Ridge beats trees under upward volume drift; real 2026 residuals surfaced (`2026-03-13`, `2026-07-16`, `2026-03-11`). |
| **W3: Imbalanced Classification & Costs** *(Business Framing + Tech, 20 pts)* | Never celebrate accuracy; PR-AUC vs. base rate; threshold tuned in dollars (`[[TN, FP], [FN, TP]]`) with **Cost vs. Capacity**. | Cutoff (`0.72`) tuned on clean `2025` val only; PR-AUC `0.674` (`3.6×` base rate `0.185`) holds at `0.586` (`3.2×` base rate) even under combined 6:00 PM proxy noise; honors `≤20%` crew cap. |
| **W4: Ensembles & SHAP Audit** *(Technical Execution, 10 pts)* | Local SHAP 1-sentence brief with actual values/direction; Global SHAP audit to catch leaked proxies. | Global SHAP decomposition (`84.5%` non-weather / `15.5%` weather; `22.2%` `lag_1`) quantitatively proves the model relies on legitimate operational drivers rather than weather leakage. |
| **W6: Responsible Deployment** *(Responsible Deployment, 5 pts)* | 2–3 real failure modes from test set (no boilerplate), stakeholder harms, HITL Confirm First, 1-page Model Card. | Discloses both Yellow proxy gaps with sensitivity tests, pairs 3 real 2026 misses with the 99th-pct escalation banner, and defines a concrete 30-day shadow pilot before rollout. |

---

## 6. Future Outlook & 30-Day Shadow-Mode Pilot Roadmap

With all 4 structural leakage vectors permanently eliminated and both operational proxies sensitivity-tested (not bounded), **no further offline hacking or 2026 re-tuning should be performed** (refitting against 2026 would introduce peeking leakage). Instead, the path from capstone MVP to production at SEA is a clean **30-day shadow-mode pilot**:

1. **Priority #1 — Close Yellow #6 (`lag_1` 6:00 PM Intraday Cutoff, worth up to `~1.7` MAE / `+0.086` PR-AUC):**  
   Capture live SEA airport operations feed snapshots at **18:00 PT daily** (`disrupted_as_of_1800` and `scheduled_departed_by_1800`), replacing full-day BTS `lag_1` totals with true 6:00 PM partial-day features and retraining on logged 18:00 snapshots once 30–60 days accumulate.
2. **Priority #2 — Close Yellow #5 (Observed vs. 24-Hr Forecast Weather, worth `~0.11` MAE / `+0.017` PR-AUC):**  
   Persist each evening's 6:00 PM NWS / Open-Meteo 24-hour forecast payload in a lightweight daily log table and retrain on historical *issued* forecasts rather than archived observed weather.
3. **Ongoing Drift & Recalibration Cadence (Addressing the 2026 `+15%` Regime Shift):**  
   Monitor rolling 30-day MAE, High-Alert recall, standby flag rate, input PSI, **and target base-rate drift** monthly; retrain quarterly on a rolling 24-month window so Ridge and Logistic Regression stay calibrated to SEA passenger growth while Station Operations Directors retain the Week 6 **Confirm First** override switch.

### Quick Judge Q&A Soundbites (For Non-Coding Teammates)

- **Q: "Isn't using historical weather from Open-Meteo Archive data leakage since you only have a forecast at 6 PM?"**  
  > *"We caught that exact proxy gap, verified free historical 24-hour forecast archives don't cover 2023–2024, and instead of guessing, stress-tested our frozen 2026 models with 100 Monte Carlo forecast-noise runs (`±3°F`, `±35%` rain, `±40%` snow, `±25%` wind). MAE moved by just `+0.11` flights (`21.02 → 21.13`), and even removing all weather still beats the 4-week baseline by `34%` because `84.5%` of the model's SHAP signal comes from published schedules, strictly `.shift(1)` prior-day lags, and calendar structure. In our 30-day shadow pilot, we log live 6 PM NWS forecasts before full rollout."*

- **Q: "Are there any other subtle timing or leakage risks left?"**  
  > *"Yes—and we quantified it. Because public BTS data is date-stamped without departure hours, `lag_1` reflects full-day yesterday rather than the ~75–80% of flights completed by 6 PM. Stress-testing `lag_1` with conservative `±20%` error plus weather forecast noise simultaneously moves MAE to `22.74`—still `31%` better than the `32.82` baseline with `3.2×` base-rate PR-AUC (`0.586`). That proved logging true `18:00` partial-day counts in our 30-day shadow pilot is actually our #1 highest-leverage production upgrade."*
