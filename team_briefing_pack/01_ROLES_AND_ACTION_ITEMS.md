# Roles & Independent Action Items (Claim 1 Role Tonight!)

Every role owns a real piece of the 40-point rubric and a ~45–60 second speaking slot on Demo Day. **Roles 2, 3, 4, and 5 require ZERO Python setup.**

---

## Role 1 — Engine & App Lead (AI-Assisted Builder)
- **Owner:** `[Assign Name]` | **Est. Time:** ~8–11 hrs (with AI coding tools)
- **Rubric Points Owned:** Technical Execution (10 pts) + Live Demo (5 pts)
- **Deliverables:**
  - [ ] Pull free Open-Meteo SEA daily weather (2023–2026) and combine with `sea_departures.csv` (strict `.shift(1)` lags, zero leakage).
  - [ ] Train BUS AN 517 model ladder (`4-Week Baseline` → `Ridge` → `LogisticRegression` → `RandomForest` → `XGBoost` + `SHAP`) with strict temporal split (`2023–2024` train / `2025` val / `2026` held-out test).
  - [ ] **By Mon Nov 30:** Export 3 flat CSVs into `data_for_team/` (`metrics_summary.csv`, `predictions_2026.csv`, `worst_15_misses_2026.csv`) + host 30-min team walkthrough.
  - [ ] **By Wed Dec 2:** Build the local 3-tab Streamlit app (`app.py`):
    - Tab 1: Evening Ops Briefing (Judge 2026 Date Picker + Reveal Actual + 1-sentence SHAP brief + Airline load + Live Tomorrow & What-If Sliders).
    - Tab 2: 2026 Scorecard + Week 3 Precision/Recall Threshold Dial & Dollar Cost Curve.
    - Tab 3: 1-Click Failure Presets + Human-in-the-Loop Confirm First Guardrail Banner.
- **Demo Day Slot (~1:30–2:00):** Drives the live Streamlit demo (1 unseen 2026 day + live What-If scenario).

---

## Role 2 — Business Case & Staffing Economics Lead (Google Sheets)
- **Owner:** `[Assign Name]` | **Est. Time:** ~4–5 hrs | **Coding Needed:** None
- **Rubric Points Owned:** Business Framing & Problem Fit (10 pts)
- **Can Start TODAY:**
  - [ ] Define the named Monday-morning user (SEA airline station manager / Port of Seattle evening duty ops lead) and what they stop doing.
  - [ ] Build a clean 1-page Google Sheet estimating SEA daily staffing economics with stated assumptions:
    - Cost of an **unnecessary standby call-in (`FP`)**: e.g., extra gate/ramp/rebooking agents × shift hours × loaded wage (`~$2,000–$3,500`).
    - Cost of an **understaffed High-disruption day (`FN`)**: overtime + passenger rebooking/vouchers + cascading turnaround delays (`~$10,000–$15,000`).
    - Realistic **standby capacity cap** (how many High-alert days/month crews can handle without burnout).
- **After Mon Nov 30 CSV Drop:**
  - [ ] Paste Role 1's 2026 confusion matrix (`[[TN, FP], [FN, TP]]`) into the Sheet → compute **Annual `$` Saved vs. 4-Week Baseline** and **Pilot ROI / Scaling Ask**.
- **Demo Day Slot (~0:45–1:00):** Opens with Problem & User (0:30) and/or closes with Business Value & Pilot Ask (0:30).

---

## Role 3 — Risk, Failure Audit & Model Card Lead (Google Docs)
- **Owner:** `[Assign Name]` | **Est. Time:** ~4–5 hrs | **Coding Needed:** None
- **Rubric Points Owned:** Responsible Deployment (5 pts)
- **Can Start TODAY:**
  - [ ] Draft our 1-page **Model Card / Deployment Blueprint** (matching Week 6 Slide 24: *Job & User, What it does, What it can touch, How we know it works, Who is watching*).
  - [ ] Write the stakeholder harm analysis:
    - False High alerts → frontline crew burnout, schedule whiplash, overtime fatigue.
    - Missed High alerts → chaotic understaffed gates, stranded regional/PNW connecting passengers.
  - [ ] Define the **Human-in-the-Loop ("Confirm First") Guardrail**: model recommends a tier at 6 PM; station manager confirms shifts by 8 PM after checking live NWS & FAA Ground Delay advisories.
- **After Mon Nov 30 CSV Drop:**
  - [ ] Review `worst_15_misses_2026.csv` (already flagged: `2026-03-13` with 371 disrupted / 172 cancelled, and `2026-07-16` with 331 disrupted). Research real weather/news/airline/FAA causes for the top 2–3 misses.
  - [ ] Hand Role 1 two crisp 2-sentence failure captions to display on App Tab 3.
- **Demo Day Slot (~0:45):** Walks through the live limitation example + Responsible Deployment guardrails.

---

## Role 4 — Narrative & Executive Deck Lead (Google Slides)
- **Owner:** `[Assign Name]` | **Est. Time:** ~5–6 hrs | **Coding Needed:** None
- **Rubric Points Owned:** Presentation & Executive Storytelling (10 pts)
- **Can Start TODAY:**
  - [ ] Build a clean **6–7 slide executive deck skeleton** (matching the 5:00 clock — no code tours, no untranslated ML jargon):
    1. Title + One-Line Hook
    2. Problem & User (6 PM SEA staffing bottleneck & cost of today's way)
    3. Approach in One Picture (Evening-before inputs → XGBoost + SHAP → Staffing Alert)
    4. Live Demo Cue Card (unseen 2026 day + limitation showcase)
    5. 2026 Results vs. 4-Week Baseline (metrics + dollar savings)
    6. Failure Modes & Human-in-the-Loop Guardrails
    7. Business Impact, Scaling Plan & Executive Ask
- **After Mon Nov 30 CSV Drop:**
  - [ ] Drop final charts, numbers, and app screenshots into Slides 5–7; tighten wording so the full presentation runs cleanly in **4:45** (15-sec safety margin).
- **Demo Day Slot (~0:45):** Presents Approach in One Picture (0:30) and introduces the Live Demo.

---

## Role 5 — QA, "Hostile Judge" & Logistics Lead
- **Owner:** `[Assign Name]` | **Est. Time:** ~4–5 hrs | **Coding Needed:** None / Light
- **Rubric Points Owned:** Live Demo Insurance + Judge Q&A Readiness
- **Can Start TODAY:**
  - [ ] Start a **1-page "Top 10 Tough Judge Q&A Cheat Sheet"** (with 2-sentence answers so *any* teammate can answer Q&A cleanly):
    - *"Who uses this on Monday morning, and what do they stop doing?"*
    - *"How do you know it works, and compared to what?"*
    - *"Wait — historical weather is observed, not forecast. Isn't that leakage?"*
    - *"Why not just use a spreadsheet or last 4 weeks?"*
    - *"What does it get wrong (like March 13), and who catches it?"*
- **After Tue/Wed App Ready:**
  - [ ] Click every button, date, and slider in the Streamlit app to catch ugly labels, slow loads, or crashes before Demo Day.
  - [ ] Record and trim the mandatory **≤60-second backup demo video**.
  - [ ] Time the **Thu Dec 3 dress rehearsal** with a stopwatch and confirm **Fri Dec 4 submission** (Deck + Model Card + Product/Repo Link).
- **Demo Day Slot (~0:45):** Presents 2026 Results vs. Baseline (or Impact & Ask) and anchors Q&A.
