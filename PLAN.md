# PLAN.md — Sea-Tac Tomorrow Roadmap, Team Silos & Decision Log

## 1. Empirical Baseline Already Verified (`sea_departures.csv`)
- **Dataset**: 603,080 SEA departures, 1,339 days (`2023-01-01` → `2026-08-31`).
- **Train (`2023–2025`, 1,096 days)**: median `83.5` disrupted/day (p25 `59`, p75 `119`, p90 `150`, max `262`).
- **Held-Out Test (`2026 Jan–Aug`, 243 days)**: median `96.0` disrupted/day (+15% shift; p25 `67`, p75 `135`, p90 `175`, max `371` on `2026-03-13` w/ 172 cancellations; #2 worst `2026-07-16` w/ 331 disrupted).
- **Naive 2026 Baselines to Beat**:
  - 28-day rolling mean ("last 4 weeks"): `MAE = 32.82`, `RMSE = 44.80`
  - 28-day rolling median: `MAE = 32.67`, `RMSE = 45.06`
  - Yesterday (`lag_1`): `MAE = 31.13`, `RMSE = 44.83`

---

## 2. Hub-and-Spoke 5-Person Operating Plan (Mixed Fluency, Zero Bottlenecks)

1. **Role 1 — Solo AI-Assisted Builder (`~8–11 hrs`)**: Owns `src/data.py`, `src/train.py`, `app.py`. Uses lean shortcuts (existing CSV + Open-Meteo single weather API + precomputed CSVs + deterministic SHAP brief). Drops 3 CSVs (`metrics_summary.csv`, `predictions_2026.csv`, `worst_15_misses_2026.csv`) for the team by **Mon, Nov 30**.
2. **Role 2 — Business & Staffing Economics Lead (`~4–5 hrs`, Google Sheets)**: Starts immediately estimating SEA staffing costs (`$/understaffed High day` vs. `$/overstaffed standby shift`). Plugs Role 1's Monday confusion matrix into Sheet to compute **Annual `$` Saved & Pilot ROI**.
3. **Role 3 — Risk, Failure Audit & Model Card Lead (`~4–5 hrs`, Google Docs)**: Drafts `MODEL_CARD.md` (1-page Deployment Blueprint, harms, HITL guardrail). On Monday, investigates top misses in `worst_15_misses_2026.csv` (e.g., `2026-03-13`, `2026-07-16`) and gives Role 1 two preset failure captions for App Tab 3.
4. **Role 4 — Narrative & Exec Deck Lead (`~5–6 hrs`, Google Slides)**: Builds 6–7 slide deck skeleton immediately with placeholders for Monday's numbers/screenshots; owns visual clarity and ruthless 4:45 time-budgeting.
5. **Role 5 — QA, Hostile Judge & Logistics Lead (`~4–5 hrs`, no/light code)**: Stress-tests Role 1's Streamlit app, records ≤60-sec backup video, writes a 1-page **Top 10 Judge Q&A Cheat Sheet** so all 5 teammates sound fluent, and manages Fri Dec 4 submission + timed rehearsals.

---

## 3. Lean 8-Day Schedule (Nov 27 → Dec 5, 2026)

- [ ] **Fri Nov 27 – Sat Nov 28 (Kickoff & Data)**: Assign Roles 1–5; initialize git repo + `uv` Python 3.12 `.venv`; build `src/data.py` (existing `sea_departures.csv` + Open-Meteo SEA daily weather + holidays + `.shift(1)` lags). Roles 2/3/4 build Sheets cost calculator, Model Card skeleton, and Slide skeleton in parallel.
- [ ] **Sun Nov 29 (De-Risk Gate)**: Build `src/train.py` with strict temporal split (`2023–2024` train / `2025` val); benchmark 4-week baseline vs. Ridge vs. Random Forest vs. XGBoost. Confirm clear lift over baseline before building UI.
- [ ] **Mon Nov 30 (Model Lock & 30-Min Team Walkthrough)**: Lock cost-weighted Low/Normal/High alert cutoffs on 2025 val; run **once-only** 2026 test evaluation; compute SHAP + residual plot; export CSVs for teammates. Hold **Sync #1 (30 min)** walking all 5 teammates through results and design choices.
- [ ] **Tue Dec 1 – Wed Dec 2 (Streamlit App & Silo Completion)**: Role 1 builds 3-tab `app.py` (Tab 1 Hero Backtest + Live Tomorrow + What-If Sliders, Tab 2 Scorecard + Threshold Dial, Tab 3 Failure Presets + HITL Guardrail). Roles 2/3/4 finalize ROI math, Failure Audit + `MODEL_CARD.md`, and Slides. Role 5 QA-tests app + writes Q&A cheat sheet.
- [ ] **Thu Dec 3 (Timed Dress Rehearsal)**: Hold **Sync #2 (45 min)** — run 5:00 pitch twice with stopwatch + hostile Q&A drill; fix UI/slide nits.
- [ ] **Fri Dec 4 (Code Freeze Noon & Submission)**: Record ≤60-sec backup video; **submit Deck + `MODEL_CARD.md` + GitHub repo link**.
- [ ] **Sat Dec 5 (Demo Day)**: Present live (app pre-opened locally before prior team finishes).

---

## 4. Dated Decision Log
- **2026-12-02**: Updated the local demo launcher to wait for Streamlit readiness and automatically open a Chrome Incognito app window on macOS, with Streamlit's default browser opening disabled.
- **2026-11-26**: Audited existing `sea_flights.py` (backward-looking KPI anomaly explainer) against Team 20's proposal and BUS AN 517 rubric (~10–14/40 as-is). Decided to pivot to **Track A: Sea-Tac Tomorrow** next-day forecasting + staffing alert app.
- **2026-11-26**: Calibrated technical scope strictly to BUS AN 517 Weeks 1–6 after reviewing Teacher Key notebooks and slides. Kept `Ridge`, `LogisticRegression`, `RandomForest`, `XGBoost`, `SHAP`, Residual Plot, Precision/Recall Threshold Dial + Dollar Cost Matrix, and Week 6 HITL Deployment Blueprint. Cut out-of-scope complexity: Quantile Regression, LightGBM, BTS re-download, and live Ollama (replaced by deterministic SHAP-to-English shift brief per Week 6 "Least Autonomy That Works").
- **2026-11-26**: Adopted 4-file Markdown memory architecture (`AGENTS.md`, `PRODUCT.md`, `COURSE_RUBRIC.md`, `PLAN.md`) modeled after the course's *Building Lovd with Claude* talk so every future T3 Code thread inherits full course + project grounding automatically.
- **2026-11-26**: Adopted Hub-and-Spoke 5-person silo plan (1 AI-assisted Solo Builder + 4 zero-code rubric silos connected via Monday CSV exports).
- **2026-11-28**: Completed `v1-working-mvp` end-to-end build! Fetched and cached Open-Meteo SEA weather (`data/sea_weather_daily.csv`), verified strict `.shift(1)` temporal pipeline, and selected **Ridge** (`val MAE 19.25` → **`2026 test MAE 21.02`**, **−36% vs. 4-week baseline `32.82`**) and **LogisticRegression** (`val PR-AUC 0.706`, cutoff `0.72` → **`2026 test PR-AUC 0.674` [3.6× base rate], Recall `62.2%`, `~$262k/yr` annualized savings vs. baseline**) strictly on 2025 validation before scoring 2026 once. Simple regularized linear models honestly beat RF/XGBoost on 703 training days while extrapolating cleanly under 2026 upward drift. Built & AppTest-verified offline 1-page Streamlit app (`app.py`), starter `MODEL_CARD.md`, walkthrough notebook (`sea_tac_tomorrow_analysis.ipynb`), and exported all 3 flat team CSVs into `team_briefing_pack/data_for_team/`.
- **2026-11-28**: Audited observed-vs.-forecast weather leakage: verified Open-Meteo `previous-runs` lacks 2023–2024 day-ahead history, decided NOT to swap weather endpoints (preserving frozen 2026 zero-peeking hygiene), and added our 100-run 24-hr Forecast-Noise Stress Test (`MAE 21.02 → 21.13`, `PR-AUC 0.657`) + Zero-Weather Ablation (`MAE 21.61`, 84.5% non-weather SHAP share) directly into `MODEL_CARD.md`.
- **2026-11-28**: Deployed live public repo (`ne1cc/seatac-tomorrow`) + Streamlit Community Cloud (`https://seatac-tomorrow-hvxvxzt8aidltcu3dpkzfw.streamlit.app/`). Added `Live Tomorrow & What-If Simulator` (`src/live.py`) running real-time Ridge + LogisticRegression + exact linear SHAP on custom inputs or live Open-Meteo SEA forecasts, plus Shift Headcount guidance, Est. Disrupted by carrier, Week 3 live P/R & Dollar Cost curves + confusion matrix, and in-app Weather-Leakage Stress Test (`feat/live-whatif-simulator`).
- **2026-11-28**: Replaced hardcoded weather-leakage numbers in `app.py` with reproducible programmatic audit (`src/leakage_audit.py`), exported `artifacts/leakage_audit.{csv,json}`, and added automated anti-leakage unit tests (`tests/test_leakage.py`) covering perturbation lag isolation, zero post-hoc target columns, temporal split separation, and 24-hr forecast-noise + zero-weather ablation robustness (`fix/leakage-audit-and-tests`).
- **2026-11-28**: Expanded `src/leakage_audit.py` and `tests/test_leakage.py` to 5/5 automated checks by adding the zero-refit 6:00 PM intraday `lag_1` cutoff stress test (`±20%` day `t−1` tail noise → `MAE 22.71`, `PR-AUC 0.588`, `22.2%` SHAP) and combined 6:00 PM proxy stress test (`MAE 22.74`, `PR-AUC 0.586`, `−31%` vs. baseline). Authored comprehensive `docs/LEAKAGE_REPORT.md`, synced `MODEL_CARD.md` + Google Drive Pack PDFs, and re-packaged `Team_20_Google_Drive_Pack.zip`.
- **2026-11-30**: Reconciled Prince & July's 2025 baseline tuning and cost-accounting review: updated `Baseline_4Wk_Rule` to tune on 2025 validation under the `≤20%` cap (**`127` flights**) and billed `$2,500` standby shift cost across **all** standby calls (`FP + TP`), shifting the headline savings from `~$262k/yr` (vs. untuned `150`, `$0` on `TP`) to **`~$125,422/yr` (`$415k → $331.5k`, `~15×` net ROI on `$7.8k` Year-1 cost)** without retraining or changing `0.72` predictions (`0` 2026 peeking). Fixed `Cost_Structure_Sensitivity` column alignment in `SEA_Staffing_Economics.xlsx`, synced `src/train.py`, `app.py`, `MODEL_CARD.md`, charts, `Demo_Deck_DRAFT.pptx`, Q&A/Runbook/Model Card PDFs, condensed `00_Team20_Project_Proposal.pdf` to a 45-sec Part-1 brief for Dr. Farah Akoum, and added `00_TEAMMATE_AI_HANDOFFS.md`.
