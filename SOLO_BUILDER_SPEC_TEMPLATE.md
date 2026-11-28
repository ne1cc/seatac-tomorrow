# Sea-Tac Tomorrow — SoloAppBuilder Specification & Architecture Template

> **How to use this template (5–10 minutes):**
> Every section below follows ML product-spec best practices and is pre-populated with **course-aligned defaults** (strictly inside BUS AN 517 Weeks 1–6).
> To lock in our architecture, review each `Your Choice` line: write **`KEEP DEFAULT`** or edit it with your preference. Once filled out, hand this file back to T3 Code and we will execute the build step-by-step against your exact spec.

---

## 1. Build Identity & Constraints

| Field | Default | Your Choice |
|---|---|---|
| **Lead Builder** | Alex Sun | `KEEP DEFAULT` |
| **Target v1-MVP Completion** | Sat, Nov 28, 2026 (unlocks 4-day team buffer Sun–Wed) | |
| **Hard Submission Freeze** | Fri, Dec 4, 2026 (12:00 PM PST) | |
| **Collaboration Mode** | Solo build `v1-mvp` on `main` → optional teammate `ui-polish` PR on `app.py` only (Sun–Tue) | |
| **Git Repository** | Initialize local git repo + push to GitHub (needed for Fri Dec 4 product link) | |
| **Python Runtime** | `uv venv --python 3.12 .venv` (system Python 3.15 lacks ML wheels) | `KEEP DEFAULT` |

---

## 2. Product Goal, Target User & Scope Fence

- **Target User (Monday-morning decision-maker):**
  - *Default:* SEA airline station manager (e.g., Alaska / Delta) or Port of Seattle evening duty operations manager at **6:00 PM**.
  - *Your Choice:* ` `
- **Core Decision Changed:**
  - *Default:* Deciding tonight whether to staff tomorrow at **LOW** (trim overtime), **NORMAL** (standard roster), or **HIGH** (call in standby gate, ramp, and rebooking crews).
  - *Your Choice:* ` `
- **Explicit Non-Goals (Scope Fence — Do NOT Build Unless Checked):**
  - [x] No live Ollama / LLM API calls (Week 6 *"Use the Least Autonomy That Works"* → deterministic SHAP-to-English brief instead)
  - [x] No Quantile Regression, LightGBM, or Deep Learning (stay strictly inside Weeks 1–4 models)
  - [x] No re-downloading BTS monthly ZIPs (use existing `sea_departures.csv`)
  - [x] No cloud database, user login, or Docker
  - [ ] *Add any other explicit non-goal here:* ` `
- **Definition of "Done" for SoloAppBuilder (`v1-mvp`):**
  1. Model beats the 4-week rolling baseline on held-out `2026` (or documents an honest, slice-specific finding).
  2. Streamlit app runs 100% offline in `<1 sec` on any unseen 2026 date + limitation preset.
  3. All 3 flat CSV exports (`metrics_summary.csv`, `predictions_2026.csv`, `worst_15_misses_2026.csv`) + screenshots are ready for teammates.

---

## 3. Data, Weather & Anti-Leakage Contract

### 3.1 Data Sources
- **Flights:** Existing `sea_departures.csv` (`603,080` rows, `1,339` days: `2023-01-01` → `2026-08-31`).
  - **KPI Target:** Daily count of departures where `DepDel15 == 1` OR `Cancelled == 1`.
- **Weather:** Free, keyless **Open-Meteo Archive API** for SEA (`lat=47.4502, lon=-122.3088`), cached once to `data/sea_weather_daily.csv` so every subsequent run is 100% offline.
  - *Default daily weather columns:* `temperature_2m_max`, `temperature_2m_min`, `precipitation_sum`, `snowfall_sum`, `wind_speed_10m_max`, `wind_gusts_10m_max`, `weather_code`.
  - *Your Choice (add/remove weather signals?):* ` `
- **Observed vs. Forecast Honesty Note:**
  - *Default:* Use historical Open-Meteo weather for `2023–2026` modeling and transparently state in `MODEL_CARD.md` (and on-screen footnote) that historical weather is observed while 6 PM live ops uses 24-hour NWS/Open-Meteo forecasts.
  - *Optional check:* [ ] Also run a quick forecast-noise test (±2°F temp, ±25% wind/precip noise on 2026 test) to quantify sensitivity? *(Yes / No)*: ` `

### 3.2 Evening-Before Feature Set (Strict Zero-Leakage)
Check the feature groups to include (all lags strictly `.shift(1)`):
- [x] **Tomorrow's Known Schedule:** `scheduled_flights`, carrier counts/shares (`AS`, `DL`, `OO`, `UA`, `WN`, `AA`)
- [x] **Calendar:** `day_of_week`, `month` (or cyclical sin/cos), `is_weekend`, `is_us_holiday`, `is_holiday_window` (±2 days around major US holidays)
- [x] **Recent Disruption Momentum (`.shift(1)` only):** `lag_1`, `lag_2`, `lag_7` disrupted count & rate; `rolling_7d_mean`, `rolling_28d_mean` (also serves as Baseline 0!), `rolling_7d_max`, `rolling_7d_std`
- [x] **SEA Daily Weather:** temp max/min, freezing flag (`tmin <= 32°F`), precip, snow, max wind speed, max wind gusts, severe weather code flag
- [ ] *Any extra feature you want tested?* ` `

### 3.3 Strict Temporal Split (Zero Peeking)
| Split | Date Range | Purpose |
|---|---|---|
| **Train** | `2023-01-01` → `2024-12-31` | Fit model weights |
| **Validation** | `2025-01-01` → `2025-12-31` | Compare models, tune hyperparameters & alert cost threshold |
| **Held-Out Test** | `2026-01-01` → `2026-08-31` (243 days) | Evaluate **ONCE** after model & thresholds are frozen |

- *Confirm temporal split (`KEEP DEFAULT` or edit):* ` `

---

## 4. Alert Tiers, Staffing Economics & Operational Actions (Week 3 Contract)

| Parameter | Default | Your Choice |
|---|---|---|
| **Tier Basis** | Raw disrupted count/day (matches proposal's *"swings from under 20 to over 300"*) | *(Count vs. Disruption Rate %)*: |
| **LOW Cutoff** | `< 60` disrupted flights (~bottom 25% of 2023–2025 train days) | |
| **NORMAL Range** | `60 – 149` disrupted flights | |
| **HIGH Cutoff** | `≥ 150` disrupted flights (~top 10% worst days in 2023–2025 train) | |
| **Cost of Missed HIGH Day (`FN`)** | `$12,000` (overtime + rebooking/vouchers + cascading delays) | |
| **Cost of Standby Call-In (`FP`)** | `$2,500` (standby gate/ramp/rebooking shift wages) | |
| **Standby Capacity Cap** | Trigger `HIGH` on `≤ 20%` of days (prevents crew burnout — Week 3 HW Q3) | |

### Recommended Operational Posture Shown in App
- **LOW:** *"Standard lean shift — hold discretionary overtime."*
- **NORMAL:** *"Standard baseline roster — monitor morning departure bank."*
- **HIGH:** *"Activate standby gate, ramp, and rebooking crew for 05:30–10:00 morning bank."*
- *Customize any alert wording above?* ` `

---

## 5. Model Ladder, Explainability & Empirical Feasibility Gate (Weeks 1–4)

### 5.1 Models to Benchmark (Directly From BUS AN 517)
- **Baseline 0 (Proposal Bar):** 28-day rolling average (`MAE = 32.82`, `RMSE = 44.80` on 2026 — already verified).
- **Regression Track (Week 2 + Week 4 — "How Many Disrupted?"):**
  - `Ridge` (regularized linear baseline) → `RandomForestRegressor` → `XGBRegressor` (early stopping on 2025 val).
  - Primary metrics: `MAE`, `RMSE`, `R²`, + **Residual Outlier Plot**.
- **High-Alert Classification Track (Week 3 + Week 4 — "Is Tomorrow HIGH?"):**
  - `LogisticRegression(class_weight="balanced")` → `RandomForestClassifier` → `XGBClassifier(scale_pos_weight=..., early_stopping_rounds=...)`.
  - Primary metrics: **PR-AUC vs. base rate** (never lead with accuracy!), **Recall**, **Precision**, **Expected Dollar Cost** (`[[TN, FP], [FN, TP]]` verified!).
- **Explainability (Week 4):**
  - Local `shap.TreeExplainer` → top 5 driver bar chart + **deterministic 1-sentence executive brief** naming top 2–3 features *with actual values and direction*.
  - Global `shap.plots.beeswarm` audit (saved for slides & Tab/Expander).

### 5.2 Empirical Feasibility Gate (Checked in Step 1 Before Building UI!)
- **Go Condition:** On `2025` validation, our best model beats the 4-week rolling baseline on `MAE` AND beats the base rate on `HIGH` alert `PR-AUC` + expected staffing `$` cost.
- **What if lift is modest (Plan B)?**
  - *Default:* Stay 100% honest (Dr. Akoum rewards honest evaluation!). Inspect **where** the model wins (e.g., severe-weather/winter storm days or high-volume peak days vs. unforecastable summer ATC/carrier meltdowns) and frame the demo around that exact operational niche.
  - *Your preference if lift is modest:* ` `

---

## 6. App UX, Visual Design & Demo Flow (`app.py`)

### 6.1 Layout Scope (Pick ONE for `v1-mvp`)
- [ ] **Option A — Lean 1-Page MVP (Recommended for speed & clarity):** Everything on one crisp scrollable briefing screen (Date Picker → Alert & Forecast vs. Baseline → 1-Sentence SHAP Brief & Bar Chart → Airline Mix → Confirm First Guardrail → `[Reveal Actual 2026 Outcome]` toggle), with Scorecard & Model Card tucked into two clean expandable sections at the bottom.
- [ ] **Option B — Clean 3-Tab Layout:** Tab 1 (`Evening Ops Brief`), Tab 2 (`2026 Scorecard & Dollar Threshold Dial`), Tab 3 (`Failure Modes, Residual Plot & Model Card`).
- *Your Choice (`A` or `B`):* ` `

### 6.2 Optional Stretch Widgets (Check ONLY If You Want Them in `v1-mvp`)
- [ ] **What-If Scenario Sliders** (Wind Gust, Precip/Snow, Scheduled Flights, Yesterday's Disruptions → live `<0.5s` re-prediction)
- [ ] **Live Tomorrow SEA Forecast Button** (fetches tonight's Open-Meteo forecast; degrades gracefully offline)
- [ ] **Interactive Dollar Cost Sliders** (lets a judge change `$12k` / `$2.5k` live and watch the optimal alert cutoff move!)

### 6.3 Visual Taste & Branding
- **Color Palette:** *Default:* Aviation Navy (`#0F2744`), Sea-Tac Teal (`#0D9488`), clean light background (`#F8FAFC`), crisp alert badges (Green/Amber/Red).
- **Jargon Guardrail:** Never show raw `"log-odds"`, `"scale_pos_weight"`, or untranslated `"PR-AUC"` on the main briefing screen — always translate into flights, `%` risk, and `$`.
- **1-Click Demo Presets to Pin at Top of App:**
  - *Default:* `Calm Day` (auto-selected true Low 2026 day) · `High-Risk Catch` (vivid 2026 High day where model beats baseline) · `Limitation: 2026-03-13` (371 disrupted / 172 cancelled shock).
  - *Any specific dates or visual preferences you want?* ` `

---

## 7. Responsible Deployment, Guardrails & Failure Modes (Week 6)

- **Automated In-App Guardrail Triggers (Amber `CONFIRM FIRST` Banner):**
  1. Always show base policy: *"Recommendation only — confirm standby shifts by 8:00 PM after checking live NWS advisories & FAA NAS status."*
  2. Escalate to high-visibility **OUT-OF-RANGE / BORDERLINE WARNING** when:
     - Any key input (wind gusts, snowfall, scheduled flights, yesterday's disruptions) exceeds the `2023–2025` training 99th percentile, **OR**
     - High-risk probability sits within `±5%` of the alert decision cutoff.
- **Real 2026 Failure Cases to Audit:**
  - `2026-03-13` (371 disrupted / 172 cancelled — extreme out-of-distribution shock)
  - Top 1–2 other misses surfaced automatically in `worst_15_misses_2026.csv` (for Role 3 to investigate).
- **Drift Metric (Week 1):** Report `2023–2025` vs. `2026` baseline shift (`+15%` median disruption increase) + Population Stability Index (`PSI`) on key inputs.
- *Any additional guardrail or harm angle you want highlighted?* ` `

---

## 8. Repository Structure & Team Handoff Contract

Planned repo layout (clean, small, readable by every teammate):

```text
ML Final Project/
├── AGENTS.md / PRODUCT.md / COURSE_RUBRIC.md / PLAN.md   # Grounding docs (already created)
├── sea_departures.csv                                    # Existing 603k-row BTS dataset
├── data/
│   └── sea_weather_daily.csv                             # Cached Open-Meteo SEA daily weather
├── src/
│   ├── data.py                                           # Load flights + fetch/cache weather + zero-leakage features
│   ├── train.py                                          # Train W2-W4 models, tune on 2025, evaluate ONCE on 2026
│   └── brief.py                                          # Deterministic SHAP -> 1-sentence plain-English shift brief
├── artifacts/
│   ├── reg_model.joblib & clf_model.joblib               # Frozen trained XGBoost models + metadata.json
│   ├── metrics_summary.csv                               # Model ladder scorecard (Baseline vs Ridge/LR/RF/XGB)
│   ├── predictions_2026.csv                              # All 243 held-out 2026 days (actual, pred, alert, SHAP top-3)
│   └── worst_15_misses_2026.csv                          # Top 15 largest 2026 errors for Role 3 failure audit
├── app.py                                                # Local Streamlit demo app (offline-safe)
├── sea_tac_tomorrow_analysis.ipynb                       # Readable W1-W4 style walkthrough notebook for teammates
├── MODEL_CARD.md                                         # 1-page Deployment Blueprint (starter draft for Role 3)
└── team_briefing_pack/data_for_team/                     # Mirror of the 3 flat CSVs for Roles 2–5
```

- *Do you also want the readable `sea_tac_tomorrow_analysis.ipynb` notebook generated alongside `src/`?* *(Default: Yes — great for Q&A fluency)*: ` `

---

## 9. SoloAppBuilder Execution Plan & Verification Gates

Once you return this filled template, we execute in **4 clean, verifiable steps** (~2.5–3.5 hrs total):

1. **Step 0 — Environment & Repo Bootstrap (~10 min)**
   - `git init` (with `.gitignore` excluding `.venv/`, large caches if needed — decide whether to track `sea_departures.csv` or keep repo light), create `uv venv --python 3.12 .venv`, install dependencies.
   - *Verify:* `python -c "import pandas, sklearn, xgboost, shap, streamlit"` exits `0`.
2. **Step 1 — Data Pipeline + 2025 Feasibility Gate (~30–40 min)**
   - Build `src/data.py`, fetch & cache `data/sea_weather_daily.csv`, run unit sanity checks (zero NaNs in test features, strict `.shift(1)` leakage test, exact date continuity).
   - Run 2025 validation benchmark (4-Week Baseline vs. Ridge/Logistic/RF/XGBoost).
   - **STOP & REVIEW GATE:** Report 2025 validation numbers to you before touching held-out `2026`.
3. **Step 2 — Once-Only 2026 Evaluation, SHAP & Team CSV Drop (~30–40 min)**
   - Lock best models & cost-tuned alert threshold → evaluate **once** on `2026` (`243` days).
   - Verify confusion matrix unpacking (`[[TN, FP], [FN, TP]]`), generate SHAP drivers, residual outlier stats, and export all `artifacts/` + mirror the 3 CSVs to `team_briefing_pack/data_for_team/`.
   - Generate `sea_tac_tomorrow_analysis.ipynb` and starter `MODEL_CARD.md`.
4. **Step 3 — Local Streamlit App (`v1-mvp`) & Demo-Day Pre-Flight (~60–90 min)**
   - Build `app.py` matching Section 6, tag `v1-working-mvp` in git.
   - **Pre-Flight Smoke Tests:**
     - [ ] Launches cleanly offline (`streamlit run app.py`) with zero tracebacks.
     - [ ] Random unseen 2026 date renders in `<1 sec` with plain-English brief + SHAP chart + Reveal Actual toggle.
     - [ ] `2026-03-13` preset clearly displays the miss + Confirm First guardrail banner.
     - [ ] All numbers in `app.py` match `artifacts/metrics_summary.csv` and `predictions_2026.csv` identically.
   - Capture 3–4 clean app screenshots for teammates' slides (and optional 5-min Streamlit Community Cloud deploy guide).

---

## 10. Your Custom Notes, Demo Ideas & Open Questions

*(Write anything else you want baked into the design — e.g., specific visual inspiration, a favorite Demo Day hook, whether a teammate is doing the `ui-polish` pass, or any questions for me before Step 0.)*

- **Notes:** ` `
- **Teammate UI Polish Pass Planned? (`Yes / No / Maybe`):** ` `
- **Want to deploy a free live URL on Streamlit Community Cloud so teammates can click it without installing Python? (`Yes / No`):** ` `
