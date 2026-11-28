# Sea-Tac Tomorrow (Team 20) — Start Here: Pivot, Goals & Timeline

**Team 20:** Prince Ovbiebo, Alex Sun, Emily Han, Suzy Lin, July Chen
**Course:** BUS AN 517 · ML/AI Methods & Applications
**Hard Submission Deadline (Deck + Model Card + Product Link):** **Friday, Dec 4, 2026**
**Demo Day (5:00 Live Pitch & Demo + 2:00 Judge Q&A):** **Saturday, Dec 5, 2026**

---

## 1. Where We Stand Today (And Why We're Pivoting)

We audited our current starter code (`sea_flights.py` + `sea_departures.csv`) against our Team 20 proposal and the 40-point Demo Day rubric:

- **What's already great:**
  - Our **proposal is strong** — clear user (SEA 6 PM station manager / Port ops), clear decision (next-day gate/ramp/rebooking staffing), clear baseline ("same as last 4 weeks").
  - Our **dataset is downloaded and clean** (`sea_departures.csv`: 603,080 SEA departures from Jan 2023 to Aug 2026 — 1,339 days).
- **What's missing in the current script (~10–14 / 40 pts as-is):**
  - `sea_flights.py` currently looks **backward** (explaining a past anomaly day from 2023 using a simple rolling rule + Ollama blurb) instead of **forecasting tomorrow**.
  - It has **no weather data**, **no predictive ML model**, **no 2023–2025 vs. 2026 test evaluation**, **no staffing alert tiers**, **no interactive app**, and **no Model Card / failure audit**.

### Our Goal for Demo Day (~36–40 / 40 pts)
Build **Sea-Tac Tomorrow (Track A — Predictive Model in a Product)**: a clean local **Streamlit web app** that runs at 6 PM each evening, predicts tomorrow's disrupted SEA departures using **only methods we learned in BUS AN 517 Weeks 1–6** (so all 5 of us can defend every number in Q&A), turns the forecast into a **cost-calibrated LOW / NORMAL / HIGH staffing alert**, explains the top drivers in **one plain-English sentence (via SHAP)**, and honestly shows where the model fails with a **Human-in-the-Loop guardrail**.

---

## 2. What Our Real Dataset Already Shows (Baselines to Beat)

- **Training period (`2023–2025`, 1,096 days):** Median **83.5** disrupted flights/day (top 10% worst days ≥ **150**; max **262**).
- **Held-out Test period (`Jan–Aug 2026`, 243 days):** Median **96.0** disrupted flights/day (**+15% upward shift**; top 10% ≥ **175**; extreme spikes of **371** disrupted / 172 cancelled on `2026-03-13` and **331** disrupted on `2026-07-16`).
- **4-Week Rolling Baseline on 2026 (our bar to beat):** Off by an average of **32.8 flights/day** (`MAE = 32.8`, `RMSE = 44.8`).

---

## 3. How We Split the Work (Zero Code Bottlenecks!)

On an 8-day deadline, having 5 people edit the same Python files creates merge headaches. Instead, we are running a **Hub-and-Spoke** model:
- **1 Builder (AI-assisted)** builds the entire Python pipeline + local Streamlit app using smart shortcuts (~8–11 hrs total) and drops **3 plain CSV files** into our shared folder by **Monday, Nov 30**.
- **4 Teammates own independent, zero-code silos** (Google Sheets, Docs, Slides, QA) that control **25 of the 40 rubric points (62.5% of our grade)** — and can start **today** without installing Python!

*(See `01_ROLES_AND_ACTION_ITEMS.md` to claim your role and checklist.)*

---

## 4. 8-Day Backwards Schedule (Nov 27 → Dec 5)

| Date | Milestone | What Happens |
|---|---|---|
| **Fri Nov 27 – Sat Nov 28** | **Kickoff & Data** | Claim Roles 1–5; Builder pulls Open-Meteo SEA weather + builds feature table. Roles 2/3/4 start Cost Sheet, Model Card draft, and Slide skeleton. |
| **Sun Nov 29** | **Model Check** | Builder benchmarks 4-Week Baseline vs. Ridge vs. Random Forest vs. XGBoost on 2025 validation to confirm clear lift. |
| **Mon Nov 30** | **Data Drop + Sync #1 (30 min)** | Builder runs once-only 2026 test evaluation and drops 3 CSVs for the team. **30-min team walkthrough** so everyone understands the numbers and design choices. |
| **Tue Dec 1 – Wed Dec 2** | **App + Silos Done** | Builder finishes 3-tab Streamlit app. Roles 2/3/4 plug Monday's numbers into ROI Sheet, Failure Audit + Model Card, and Slides. Role 5 QA-tests app + writes Q&A Cheat Sheet. |
| **Thu Dec 3** | **Sync #2 — Dress Rehearsal (45 min)** | Run the full 5:00 pitch twice with a stopwatch (target **4:45**) + hostile judge Q&A drill; fix final polish items. |
| **Fri Dec 4** | **Hard Submission (Noon Freeze)** | Record ≤60-sec backup demo video. **Submit Deck + Model Card + Product/Repo Link.** |
| **Sat Dec 5** | **Demo Day** | 5:00 live presentation + demo, 2:00 judge Q&A. App pre-opened locally before the team before us finishes. |

---

## 5. Four Quick Team Decisions to Confirm Tonight

Reply in group chat if you want to tweak any of these defaults (otherwise we lock them in):
1. **Alert tiers:** `LOW` (<60 disrupted/day), `NORMAL` (60–149), `HIGH` (≥150, ~top 10% worst days).
2. **Starting staffing cost assumptions:** Understaffed `HIGH` day ≈ `$12,000` vs. standby call-in ≈ `$2,500` (~5:1), capped at ≤20% of days so we don't burn out crews *(Role 2 can refine exact `$` in Sheets)*.
3. **Weather source:** Free keyless Open-Meteo SEA weather API (identical schema for 2023–2026 history and live tomorrow forecast).
4. **Demo format:** Clean 3-tab local Streamlit app + a readable W1–W4-style notebook so everyone can follow the steps.
