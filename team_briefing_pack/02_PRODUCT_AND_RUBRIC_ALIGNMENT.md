# Product Blueprint & BUS AN 517 Rubric Alignment

We intentionally designed **Sea-Tac Tomorrow** to stay **100% inside BUS AN 517 Weeks 1–6** — nothing exotic, nothing a teammate can't explain in 2-minute judge Q&A.

---

## 1. How Our Product Uses Exactly What We Learned in Class

| Course Week | What We Learned | How It Shows Up in Sea-Tac Tomorrow |
|---|---|---|
| **Week 1** | Evaluation lifecycle, drift (PSI), ***"Compared to what?"*** | Strict temporal split (`2023–2024` train → `2025` val → `2026` held-out test), +15% 2026 drift check, every metric sits next to the 4-week baseline. |
| **Week 2** | Regression, Ridge/Lasso, Residual Plot & outlier trap | Predict next-day disrupted flight count (`MAE` / `RMSE`); residual plot flags extreme 2026 shocks (`2026-03-13`). |
| **Week 3** | Classification, PR-AUC vs. base rate, Threshold Dial, Asymmetric `$` Costs vs. Capacity | Classify `HIGH` disruption days; pick the alert threshold on 2025 validation using real staffing `$` costs (`FN` understaffing ≫ `FP` standby) + standby capacity cap. |
| **Week 4** | Random Forest vs. XGBoost, Local SHAP Waterfall & Global SHAP Audit | Compare RF vs. XGBoost honestly; translate top 2–3 SHAP features (with actual values & direction) into a **1-sentence executive brief** for the station manager. |
| **Weeks 5–6** | **"Use the Least Autonomy That Works"**, HITL Confirm First, 1-Page Deployment Blueprint | Skip unpredictable live LLM calls (deterministic SHAP-to-English brief instead); require 8 PM manager **Confirm First** before calling in standby crews; submit 1-page Model Card. |

---

## 2. What the Live Demo Looks Like (3-Tab Local Streamlit App)

Runs locally on our Demo Day laptop (zero Wi-Fi risk):

1. **Tab 1 — Evening Ops Briefing (Hero Live Demo):**
   - **Judge 2026 Date Picker:** Judge names *any* date in Jan–Aug 2026 → app loads only prior-evening info → shows **LOW / NORMAL / HIGH staffing badge**, predicted disrupted flights (±1 MAE range) vs. 4-week baseline, **1-sentence plain-English driver brief + SHAP chart**, **Airline exposure table**, and a **"Reveal Actual 2026 Outcome"** button.
   - **Live Tomorrow + What-If Simulator:** Pulls tonight's live SEA weather forecast + 4 sliders (Wind Gust, Rain/Snow, Scheduled Flights, Yesterday's Disruptions) that update the alert live in <1 second.
2. **Tab 2 — 2026 Scorecard & Business Impact:**
   - Model comparison table (4-Week Baseline vs. Ridge vs. RF vs. XGBoost) + Week 3 Precision/Recall Threshold Dial + Annual `$` Saved + 2026 timeline chart.
3. **Tab 3 — Failure Modes, Guardrails & Model Card:**
   - **1-Click Limitation Presets** (e.g., `2026-03-13`: 371 disrupted / 172 cancelled) proving what evening-before data cannot catch.
   - **Confirm First Guardrail Banner** triggered when weather/schedule is out-of-range or near the alert cutoff.

---

## 3. 40-Point Rubric & Strict 5:00 Demo Day Clock

| Segment | Time | Rubric Focus | What We Say / Show |
|---|---:|---|---|
| **1. Problem & User** | 0:30 | Business Framing (10 pts) | SEA 6 PM station manager, staffing decision, dollar cost of under- vs. over-staffing today. |
| **2. Approach** | 0:30 | Technical Execution (10 pts) | Evening-before inputs → temporal split → XGBoost + SHAP → cost-calibrated staffing alert (one visual). |
| **3. Live Demo** | 2:00 | Live Demo (5 pts) + Deployment (5 pts) | **1:20** unseen 2026 date (or judge pick) + What-If slider → **0:40** 1-click limitation day (`2026-03-13`) + HITL guardrail. |
| **4. Results & Risks** | 1:00 | Technical (10) + Deployment (5) | 2026 metrics & `$` saved vs. 4-week baseline; 2–3 concrete failure modes & who catches them. |
| **5. Impact & Ask** | 0:30 | Presentation (10 pts) | Annual ops value, low-cost shadow-mode pilot ask at SEA, clear close by **4:45**. |
| **Judge Q&A** | 2:00 | All 5 teammates ready | Backed by Role 5's 1-page Q&A Cheat Sheet. |
